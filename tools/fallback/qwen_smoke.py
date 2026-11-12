import sys, time, json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
def main():
    from crossbot.vlm import OpenAICompatibleVLM
    from crossbot.fallback.codegen import ProgramWriter
    from crossbot.fallback.robots.xarm import XArmCellAPI
    from crossbot.fallback.robots.go2 import Go2API
    from crossbot.fallback.sandbox import validate_program
    vlm=OpenAICompatibleVLM(timeout=120,max_tokens=1500)
    cases=[(XArmCellAPI(None,None),['white cup','tray'],'move the white cup from the handover area onto the tray using the right arm'),
           (XArmCellAPI(None,None),['brew button'],'press the brew button with the left arm'),
           (Go2API(None),['customer'],'navigate to the memory entity region_lounge and look for customer')]
    results=[]
    for api,objs,instruction in cases:
        t=time.time(); attempts=[]; reason='primary_failed'
        writer=ProgramWriter(vlm)
        for attempt in range(2):
            try:
                p=writer.write(api,objs,reason,instruction)
                _,_,undefined=validate_program(p['code'],api.callable_names(),allow_defs=p['allow_defs'])
                a={'code':p['code'],'llm_calls':p['calls'],'valid':not undefined,'executed':False}
                attempts.append(a)
                break
            except Exception as e:
                a={'error':type(e).__name__+': '+str(e),'generated':writer.last_attempt,'valid':False,'executed':False}
                attempts.append(a)
                reason='Previous program rejected: '+str(e)+'. Use only direct documented API calls; do not inspect extra fields or call methods.'
        r={'instruction':instruction,'attempts':attempts,'valid':attempts[-1]['valid'],'executed':False,'wall_s':round(time.time()-t,3)}
        results.append(r); print(json.dumps(r),flush=True)
    Path('runs/fallback').mkdir(parents=True, exist_ok=True)
    json.dump({'model':vlm.model,'generation_only':True,'results':results},open('runs/fallback/qwen_smoke.json','w'),indent=2)
if __name__=='__main__': main()
