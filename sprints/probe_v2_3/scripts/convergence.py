from base23 import *
import inspect,textwrap
import train22

def build():
    src=inspect.getsource(train22.train);src=src[:src.index('    torch.save(net.cpu()')];src=src.replace("cp=CK/f'{kind}_{seed}.pt';assert not cp.exists();", "assert not (WEIGHTS/f'{kind}_step6000.pt').exists();").replace('range(300)','range(6000)');src=src.replace('loss.backward();log.append', '''record=(step%100==99 or step<3); effective={}
        if record:
            for tag,loss1 in [('hit',.10*hc),('free',.20*fc)]:
                gu,gd=torch.autograd.grad(loss1,(u,dis),retain_graph=True,allow_unused=True);effective[tag+'_upstream_grad']=float(gu.norm());effective[tag+'_distal_grad']=float(gd.norm())
        loss.backward();log.append''');src+="""        if record:
            grad=lambda mod:sum(float(t.grad.square().sum()) for t in mod.parameters() if t.grad is not None)**.5
            log[-1].update(effective,probe_encoder_grad=grad(net.enc),attention_grad=grad(net.attn),hit_count=int(hit.sum()),hits_clipped_350=int(((dist>=.35)&hit).sum()),predicted_angle_var=float(p.gather(1,rig.idx[b['f']]).var(0).mean()),gt_angle_var=float(b['ang'].var(0).mean()))
        if step+1 in (300,1000,3000,6000):
            saveweights(net,WEIGHTS/f'{kind}_step{step+1}.pt');put(TMP/f'gradient_{kind}_{step+1}.csv',[r for r in log if 'probe_encoder_grad' in r]);print('checkpoint',kind,step+1,flush=True)
""";glob=dict(globals());exec(compile(src,'v23-matched-convergence','exec'),glob);return glob['train']
if __name__=='__main__':
    bank=trainbank();rig=Rig();fn=build()
    for k in ('K2','K3'):fn(k,7201,bank,rig)
