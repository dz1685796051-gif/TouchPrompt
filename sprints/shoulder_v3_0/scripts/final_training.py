import os
os.environ['TP_V3_FULL']='1'
from learn import *
from report import report

def main():
    mode='full';d=OUT/mode;summary=json.loads((d/'scenes_done.json').read_text());assert summary['frames']==12000 and summary['identities']==list(ALL);assert len(list(d.glob('M*/p*/o*/*/geometry.csv')))==12000
    from snapshot_eval import split_and_controls, validate_snapshot
    assert SEED==7201
    paths,donors=split_and_controls(d)
    est=setup(SEED)
    for step in STAGES:
        train(mode,est,seed=SEED,steps=step)
        validate_snapshot(d,est,step,paths,donors)
        report(mode,step,SEED)
    dump(d/'shortlist.json',dict(completed_seed=SEED,automatic_additional_seeds=[],decision='deferred_to_user_after_single_seed_review'))
if __name__=='__main__':main()
