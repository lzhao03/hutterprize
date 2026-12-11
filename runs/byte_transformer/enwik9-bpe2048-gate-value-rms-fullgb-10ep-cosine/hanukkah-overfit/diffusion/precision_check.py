from test_400 import *
with (ROOT.parents[4]/'data/enwik9').open('rb') as f:
    f.seek(45547145);raw=f.read(2129)
alphabet,y=np.unique(np.frombuffer(raw,np.uint8),return_inverse=True)
y=y.astype('int64'); k=len(alphabet)
fixed=examples(y,k,0)
random=tuple(torch.cat(col) for col in zip(*(examples(y,k,i) for i in range(1,17))))
report={}
for mode in ('qat','float'):
    torch.manual_seed(827)
    m=Model(k,4);opt=torch.optim.Adam(m.parameters(),lr=.025); rows=[]
    for step in range(1,2401):
        data=random if step<1000 and step%3==0 else fixed
        idx=torch.randint(len(data[0]),(384,))
        ctx,pos,t,lab=[v[idx] for v in data]
        opt.param_groups[0]['lr']=.025*(1+math.cos(math.pi*(step-1)/2399))/2
        params=qat_params(m) if mode=='qat' and step>400 else list(m.parameters())
        loss=F.cross_entropy(m(ctx,pos,t,params),lab)
        opt.zero_grad();loss.backward();opt.step()
        if step in (400,1200,2400):
            params,_=unpack(pack(m),m)
            rows.append(dict(step=step,float_payload=len(codec(m,list(m.parameters()),len(y),k,y=y)),
                             four_bit_payload=len(codec(m,params,len(y),k,y=y))))
    report[mode]=rows
print(report)
(ROOT/'precision_check.json').write_text(json.dumps(report,indent=2))
