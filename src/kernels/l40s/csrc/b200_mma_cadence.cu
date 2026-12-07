// B200 CTA-group-1 BF16 MMA service and completion times with hot SMEM inputs.
// Build with nvcc -O3 -std=c++17 -arch=sm_100a b200_mma_cadence.cu -o cadence.
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <set>
#include <vector>

namespace {
constexpr int reserved_bytes = 128 * 1024, sweeps = 7;
using U64 = unsigned long long;
enum class Mode { Burst, WaitPair, TwoPairs, FourPairs, CommitPair, CommitFour, CommitEight };
struct Sample { U64 issued, complete; float result; unsigned sm; };
struct Calibration { U64 clocks, ns; };

void check(cudaError_t err) {
    if (err != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(err)); std::exit(1); }
}
__device__ __forceinline__ unsigned shared_addr(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ U64 ticks() {
    U64 t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t) :: "memory"); return t;
}
__device__ __forceinline__ U64 nanos() {
    U64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t;
}
__device__ __forceinline__ unsigned sm_id() {
    unsigned s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); return s;
}
__device__ __forceinline__ void init(U64* b) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(shared_addr(b)) : "memory");
}
__device__ __forceinline__ void commit(U64* b) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                 :: "r"(shared_addr(b)) : "memory");
}
__device__ __forceinline__ void await_done(U64* b) {
    asm volatile("{ .reg .pred ok; check: mbarrier.try_wait.parity.shared::cta.b64 ok,[%0],0; "
                 "@!ok bra.uni check; }" :: "r"(shared_addr(b)) : "memory");
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}
template<int Swizzle> __device__ __forceinline__ U64 desc(const unsigned short* ptr) {
    constexpr U64 layout = Swizzle == 128 ? 2ull : 4ull;
    return (layout << 61) | (1ull << 46) | (U64(Swizzle/2) << 32) | (1ull << 16) | (shared_addr(ptr) >> 4);
}
template<int N, int M=64> __device__ __forceinline__ void mma(unsigned dst, U64 a, U64 b, bool add) {
    // BF16 A and B and FP32 D. Only the elected lane issues.
    constexpr unsigned id = (1u<<4)|(1u<<7)|(1u<<10)|((N/8)<<17)|((M/16u)<<24);
    asm volatile("{ .reg .pred p; setp.ne.u32 p,%4,0; tcgen05.mma.cta_group::1.kind::f16 "
                 "[%0], %1, %2, %3, {%5,%5,%5,%5}, p; }" ::
                 "r"(dst),"l"(a),"l"(b),"r"(id),"r"(unsigned(add)),"r"(0u) : "memory");
}

template<int N, int Count, Mode mode>
__global__ void probe(Sample* out) {
    extern __shared__ __align__(128) unsigned char raw[];
    auto* a = reinterpret_cast<unsigned short*>((reinterpret_cast<uintptr_t>(raw)+1023) & ~uintptr_t(1023));
    constexpr int a_stride = N == 128 ? 64 : 32;
    auto* b = a + 64*a_stride;
    auto* bars = reinterpret_cast<U64*>(b + N*32);
    auto* handle = reinterpret_cast<unsigned*>(bars+34);
    for (int i=threadIdx.x; i<64*a_stride+N*32; i+=blockDim.x) a[i]=0x3f80u; // BF16 1.0
    // A private mbarrier per commit, plus one for the untimed initialized accumulator.
    for (int i=threadIdx.x; i<34; i+=blockDim.x) init(bars+i);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256; "
                 "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" :: "r"(shared_addr(handle)) : "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const unsigned dst = *handle;
    U64 issued=0, complete=0;
    if (threadIdx.x==0) {
        U64 a0=desc<a_stride*2>(a), a1=desc<a_stride*2>(a+16), b0=desc<64>(b), b1=desc<64>(b+16);
        mma<N>(dst,a0,b0,false);
        commit(bars+33);
        await_done(bars+33);
        asm volatile("" : "+l"(a0), "+l"(a1), "+l"(b0), "+l"(b1) :: "memory");
        constexpr int group = mode==Mode::CommitFour ? 4 : mode==Mode::CommitEight ? 8 : 2;
        constexpr int in_flight = mode==Mode::WaitPair ? 1 : mode==Mode::TwoPairs ? 2 :
                                  mode==Mode::FourPairs ? 4 : 0;
        static_assert(mode==Mode::Burst || (Count>0 && Count%group==0));
        const U64 start=ticks();
        #pragma unroll
        for (int i=0; i<Count; ++i) {
            mma<N>(dst,(i&1)?a1:a0,(i&1)?b1:b0,true);
            if constexpr (mode!=Mode::Burst) {
                if ((i+1)%group==0 && i+1<Count) {
                    const int slot = i/group;
                    commit(bars+slot);
                    if constexpr (in_flight>0)
                        if (slot+1>=in_flight) await_done(bars+slot+1-in_flight);
                }
            }
        }
        issued=ticks()-start;
        constexpr int last = mode==Mode::Burst ? 0 : (Count-1)/group;
        commit(bars+last);
        await_done(bars+last);
        complete=ticks()-start;
        if constexpr (mode!=Mode::Burst && mode!=Mode::WaitPair) {
            // The timed interval ends when the final dependent MMA completes.
            for (int i=0;i<last;++i) await_done(bars+i);
        }
    }
    __syncwarp();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    unsigned val;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1]; "
                 "tcgen05.wait::ld.sync.aligned;" : "=r"(val) : "r"(dst) : "memory");
    if (threadIdx.x==0) out[blockIdx.x]={issued,complete,__uint_as_float(val),sm_id()};
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncwarp();
    asm volatile("tcgen05.fence::after_thread_sync; tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;"
                 :: "r"(dst) : "memory");
}

__global__ void clock_ratio(Calibration* out) {
    // The 128 KiB launch reservation also forces one block per SM here.
    extern __shared__ __align__(128) unsigned char raw[];
    if (threadIdx.x==0) {
        raw[0]=0;
        const U64 n=nanos(), c=ticks();
        while (ticks()-c < 262144) {}
        const U64 e=ticks(), f=nanos();
        out[blockIdx.x]={e-c,f-n};
    }
}

struct Case {
    int n, count;
    Mode mode;
    void (*launch)(Sample*,int);
    void (*configure)();
};
template<int N,int Count,Mode M=Mode::Burst> Case make_case() {
    return {N,Count,M, [](Sample* d,int sms){ probe<N,Count,M><<<sms,32,reserved_bytes>>>(d); },
            []{ check(cudaFuncSetAttribute(probe<N,Count,M>,cudaFuncAttributeMaxDynamicSharedMemorySize,reserved_bytes)); }};
}
template<int N> void add_cases(std::vector<Case>& cases) {
    for (auto c : {make_case<N,0>(),make_case<N,1>(),make_case<N,2>(),make_case<N,4>(),make_case<N,8>(),
                   make_case<N,16>(),make_case<N,32>(),make_case<N,64>(),
                   make_case<N,64,Mode::WaitPair>(),make_case<N,64,Mode::TwoPairs>(),
                   make_case<N,64,Mode::FourPairs>(),make_case<N,64,Mode::CommitPair>(),
                   make_case<N,64,Mode::CommitFour>(),make_case<N,64,Mode::CommitEight>()}) cases.push_back(c);
}
template<class T> T quantile(std::vector<T> v, double q) {
    auto i=v.begin()+static_cast<size_t>((v.size()-1)*q); std::nth_element(v.begin(),i,v.end()); return *i;
}
void distribution(const char* key,const std::vector<U64>& v) {
    std::printf("\"%s\":{\"p10\":%llu,\"p50\":%llu,\"p90\":%llu}",key,
                quantile(v,.1),quantile(v,.5),quantile(v,.9));
}

struct TileSample {
    U64 start_ns, end_ns, cycles;
    unsigned sm, mismatched_elements;
};

template<int M, int N, int Accumulators, bool Skinny = false>
__global__ void tile_probe(TileSample* samples, int count) {
    extern __shared__ __align__(128) unsigned char raw[];
    auto* a = reinterpret_cast<unsigned short*>((reinterpret_cast<uintptr_t>(raw)+1023) & ~uintptr_t(1023));
    constexpr int a_stride = N == 128 ? 64 : 32;
    auto* b = a + M*a_stride;
    // For the transpose, the 64-token operand keeps its 128-byte rows on the B side.
    constexpr int b_stride = Skinny && M == 128 ? 64 : 32;
    auto* bars = reinterpret_cast<U64*>(b + N*b_stride);
    auto* handle = reinterpret_cast<unsigned*>(bars + 2);
    auto* mismatches = handle + 1;
    constexpr int columns = Skinny ? 256 : 2*N;
    if constexpr (Skinny) {
        // Each logical row is constant across K. The full output has an exactly
        // representable, nonuniform value for every (row,column) in both orientations.
        for (int i=threadIdx.x; i<M*a_stride; i+=blockDim.x)
            a[i] = __float_as_uint(float(1+i/a_stride)) >> 16;
        for (int i=threadIdx.x; i<N*b_stride; i+=blockDim.x)
            b[i] = __float_as_uint(float(1+i/b_stride)) >> 16;
    } else {
        for (int i=threadIdx.x; i<M*a_stride+N*b_stride; i+=blockDim.x) a[i] = 0x3f80u;
    }
    if (threadIdx.x == 0) {
        init(bars);
        init(bars+1);
        *mismatches = 0;
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if (threadIdx.x < 32)
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1; "
                     "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
                     :: "r"(shared_addr(handle)), "n"(columns) : "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const unsigned base = *handle;
    TileSample sample{};
    if (threadIdx.x == 0) {
        U64 a0=desc<a_stride*2>(a), a1=desc<a_stride*2>(a+16);
        U64 b0=desc<b_stride*2>(b), b1=desc<b_stride*2>(b+16);
        mma<N,M>(base, a0, b0, false);
        if constexpr (Accumulators == 2) {
            // Distinct seeds detect accidental aliasing in either destination.
            mma<N,M>(base+N, a0, b0, false);
            mma<N,M>(base+N, a0, b0, true);
        }
        commit(bars);
        await_done(bars);
        asm volatile("" : "+l"(a0), "+l"(a1), "+l"(b0), "+l"(b1) :: "memory");
        sample.sm = sm_id();
        sample.start_ns = nanos();
        const U64 start = ticks();
        // Same total instructions and operand order. Only the second destination varies.
        for (int group=0; group<count; group+=8) {
            #pragma unroll
            for (int i=0; i<8; i+=2) {
                mma<N,M>(base, a0, b0, true);
                mma<N,M>(base+(Accumulators-1)*N, a1, b1, true);
            }
        }
        commit(bars+1);
        await_done(bars+1);
        sample.cycles = ticks()-start;
        sample.end_ns = nanos();
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    unsigned errors = 0;
    const unsigned warp = threadIdx.x/32, lane = threadIdx.x%32;
    for (int dest=0; dest<Accumulators; ++dest) {
        const int sums = 1+dest+count/Accumulators;
        for (int col=0; col<N; ++col) {
            unsigned bits;
            const unsigned addr = base + dest*N + col + ((warp*32)<<16);
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1]; "
                         "tcgen05.wait::ld.sync.aligned;" : "=r"(bits) : "r"(addr) : "memory");
            // The M64 layout uses the first 16 of each warp's 32 TMEM rows.
            const int row = warp*(M/4) + lane;
            const float expected = 16.f*sums*(Skinny ? (row+1)*(col+1) : 1);
            if ((M == 128 || lane < 16) && __uint_as_float(bits) != expected) ++errors;
        }
    }
    if (errors) atomicAdd(mismatches, errors);
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) {
        sample.mismatched_elements = *mismatches;
        samples[blockIdx.x] = sample;
    }
    if (threadIdx.x < 32)
        asm volatile("tcgen05.fence::after_thread_sync; tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                     :: "r"(base), "n"(columns) : "memory");
}

struct TileCase {
    int m, n, accumulators;
    void (*launch)(TileSample*, int, int);
};
template<int M, int N, int A, bool Skinny = false> TileCase tile_case() {
    check(cudaFuncSetAttribute(tile_probe<M,N,A,Skinny>, cudaFuncAttributeMaxDynamicSharedMemorySize, reserved_bytes));
    return {M,N,A, [](TileSample* d, int sms, int count) {
        tile_probe<M,N,A,Skinny><<<sms,128,reserved_bytes>>>(d,count);
    }};
}

int run_tile_sweep(int sms, const std::vector<TileCase>& shapes) {
    constexpr std::array<int,2> counts = {64,512};
    const int num = int(shapes.size()*counts.size());
    const size_t total = size_t(sweeps)*num*sms;
    TileSample* dev;
    Calibration* cal;
    check(cudaMalloc(&dev,total*sizeof(TileSample)));
    check(cudaMalloc(&cal,sweeps*sms*sizeof(Calibration)));
    check(cudaFuncSetAttribute(clock_ratio,cudaFuncAttributeMaxDynamicSharedMemorySize,reserved_bytes));
    for (int j=0; j<128; ++j) shapes[j%shapes.size()].launch(dev,sms,64);
    for (int round=0; round<sweeps; ++round) {
        clock_ratio<<<sms,32,reserved_bytes>>>(cal+round*sms);
        for (int j=0; j<num; ++j) {
            const int k=(round+((round&1)?num-j:j))%num;
            shapes[k%shapes.size()].launch(dev+(size_t(round)*num+k)*sms,sms,counts[k/shapes.size()]);
        }
    }
    check(cudaGetLastError());
    std::vector<TileSample> samples(total);
    std::vector<Calibration> clocks(sweeps*sms);
    check(cudaMemcpy(samples.data(),dev,total*sizeof(TileSample),cudaMemcpyDeviceToHost));
    check(cudaMemcpy(clocks.data(),cal,clocks.size()*sizeof(Calibration),cudaMemcpyDeviceToHost));
    std::vector<double> ghz;
    for (const auto& clock:clocks) {
        if (!clock.ns) return 3;
        ghz.push_back(double(clock.clocks)/clock.ns);
    }
    const double freq=quantile(ghz,.5);
    std::printf("RESULT {\"sms\":%d,\"sweeps\":%d,\"clock_ghz\":%.6f,\"dense_peak_pflops\":2.25,"
                "\"shared_reservation_bytes\":%d,\"cases\":[",sms,sweeps,freq,reserved_bytes);
    bool pass=true;
    for (int k=0; k<num; ++k) {
        const auto& shape=shapes[k%shapes.size()];
        const int count=counts[k/shapes.size()];
        const double ops=2.*shape.m*shape.n*16*count*sms;
        std::vector<U64> cycles, spans;
        std::vector<double> rates;
        int min_sms=sms;
        U64 errors=0;
        for (int round=0; round<sweeps; ++round) {
            U64 start=std::numeric_limits<U64>::max(), end=0;
            std::set<unsigned> ids;
            for (int b=0; b<sms; ++b) {
                const auto& s=samples[(size_t(round)*num+k)*sms+b];
                if (s.end_ns<=s.start_ns || s.cycles==0) return 3;
                ids.insert(s.sm);
                errors+=s.mismatched_elements;
                cycles.push_back(s.cycles);
                start=std::min(start,s.start_ns);
                end=std::max(end,s.end_ns);
            }
            min_sms=std::min(min_sms,int(ids.size()));
            spans.push_back(end-start);
            rates.push_back(ops/(1.e6*(end-start)));
        }
        pass &= !errors && min_sms==sms;
        std::printf("%s{\"m\":%d,\"n\":%d,\"k\":16,\"accumulators\":%d,\"count\":%d,"
                    "\"min_distinct_sms\":%d,\"mismatched_elements\":%llu,",k?",":"",
                    shape.m,shape.n,shape.accumulators,count,min_sms,errors);
        distribution("completion_cycles",cycles);
        std::printf(",");
        distribution("grid_span_ns",spans);
        std::printf(",\"grid_pflops\":{\"p10\":%.6f,\"p50\":%.6f,\"p90\":%.6f},"
                    "\"sm_equivalent_pflops\":%.6f,\"sweep_grid_spans_ns\":[",quantile(rates,.1),
                    quantile(rates,.5),quantile(rates,.9),ops*freq/(1.e6*quantile(cycles,.5)));
        for (int i=0; i<sweeps; ++i) std::printf("%s%llu",i?",":"",spans[i]);
        std::printf("]}");
    }
    std::printf("],\"outputs_pass\":%s}\n",pass?"true":"false");
    check(cudaFree(cal));
    check(cudaFree(dev));
    return pass?0:1;
}
} // namespace

int main(int argc, char** argv) {
    cudaDeviceProp props{};
    check(cudaGetDeviceProperties(&props,0));
    const int sms=props.multiProcessorCount;
    if (props.major!=10 || props.minor!=0 || props.sharedMemPerMultiprocessor>=2*reserved_bytes) return 2;
    if (argc == 2 && std::strcmp(argv[1],"--tile-sweep")==0)
        return run_tile_sweep(sms,{tile_case<64,128,1>(), tile_case<64,128,2>(),
            tile_case<128,128,1>(), tile_case<128,128,2>(), tile_case<64,256,1>(),
            tile_case<64,256,2>(), tile_case<128,256,1>(), tile_case<128,256,2>()});
    if (argc == 2 && std::strcmp(argv[1],"--skinny")==0)
        return run_tile_sweep(sms,{tile_case<64,128,1,true>(), tile_case<128,64,1,true>(),
                                  tile_case<64,128,2,true>(), tile_case<128,64,2,true>()});
    if (argc != 1) return 2;
    std::vector<Case> cases; add_cases<128>(cases); add_cases<256>(cases);
    const int num=static_cast<int>(cases.size());
    Sample* dev=nullptr; Calibration* cal=nullptr;
    const size_t size=size_t(sms)*num*sweeps;
    check(cudaMalloc(&dev,size*sizeof(Sample)));
    check(cudaMalloc(&cal,size_t(sms)*sweeps*sizeof(Calibration)));
    for (auto& c:cases) c.configure();
    check(cudaFuncSetAttribute(clock_ratio,cudaFuncAttributeMaxDynamicSharedMemorySize,reserved_bytes));
    for (int i=0;i<128;++i) cases[7].launch(dev,sms);
    for (int round=0;round<sweeps;++round) {
        clock_ratio<<<sms,32,reserved_bytes>>>(cal+round*sms);
        for (int j=0;j<num;++j) {
            const int k=(round+((round&1)?num-j:j))%num;
            cases[k].launch(dev+(size_t(round)*num+k)*sms,sms);
        }
    }
    check(cudaGetLastError());
    std::vector<Sample> host(size);
    std::vector<Calibration> calibration(sms*sweeps);
    check(cudaMemcpy(host.data(),dev,size*sizeof(Sample),cudaMemcpyDeviceToHost));
    check(cudaMemcpy(calibration.data(),cal,calibration.size()*sizeof(Calibration),cudaMemcpyDeviceToHost));
    std::vector<double> frequencies;
    for (auto s:calibration) { if (!s.ns) return 3; frequencies.push_back(double(s.clocks)/s.ns); }
    std::printf("RESULT {\"sms\":%d,\"sweeps\":%d,\"shared_reservation_bytes\":%d,"
                "\"clock_ghz\":{\"p10\":%.6f,\"p50\":%.6f,\"p90\":%.6f},\"cases\":[",
                sms,sweeps,reserved_bytes,quantile(frequencies,.1),quantile(frequencies,.5),quantile(frequencies,.9));
    bool pass=true;
    for (int k=0;k<num;++k) {
        const Case& c=cases[k];
        const char* mode=c.mode==Mode::Burst?"burst":c.mode==Mode::WaitPair?"wait_each_pair":
                         c.mode==Mode::TwoPairs?"two_pairs_in_flight":c.mode==Mode::FourPairs?"four_pairs_in_flight":
                         c.mode==Mode::CommitFour?"commit_every_four":c.mode==Mode::CommitEight?"commit_every_eight":
                         "commit_each_pair";
        std::vector<U64> issue,end,drain,round_issue,round_end;
        int min_sms=sms, errors=0;
        for (int round=0;round<sweeps;++round) {
            std::set<unsigned> ids; std::vector<U64> ri,re;
            for (int b=0;b<sms;++b) {
                const auto& s=host[(size_t(round)*num+k)*sms+b];
                errors += s.result!=16.f*(c.count+1) || s.complete<s.issued;
                ids.insert(s.sm); issue.push_back(s.issued); end.push_back(s.complete);
                drain.push_back(s.complete-s.issued); ri.push_back(s.issued); re.push_back(s.complete);
            }
            min_sms=std::min(min_sms,int(ids.size()));
            round_issue.push_back(quantile(ri,.5)); round_end.push_back(quantile(re,.5));
        }
        pass &= errors==0;
        std::printf("%s{\"m\":64,\"n\":%d,\"k\":16,\"count\":%d,\"mode\":\"%s\",\"min_distinct_sms\":%d,\"bad_samples\":%d,",k?",":"",c.n,c.count,mode,min_sms,errors);
        distribution("issue_cycles",issue); std::printf(","); distribution("completion_cycles",end);
        std::printf(","); distribution("drain_cycles",drain);
        std::printf(",\"sweep_issue_medians\":[");
        for (int i=0;i<sweeps;++i) std::printf("%s%llu",i?",":"",round_issue[i]);
        std::printf("],\"sweep_completion_medians\":[");
        for (int i=0;i<sweeps;++i) std::printf("%s%llu",i?",":"",round_end[i]);
        std::printf("]}");
    }
    std::printf("],\"outputs_pass\":%s}\n",pass?"true":"false");
    check(cudaFree(cal)); check(cudaFree(dev)); return pass?0:1;
}
