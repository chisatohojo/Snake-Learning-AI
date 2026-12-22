"""Phase 10.4 tests with no experiment artifact dependency."""
from copy import deepcopy

import pytest

from snake_learning_ai import phase103
from snake_learning_ai.phase103_report import followup, moving, standardize
from snake_learning_ai.phase104 import NAMES, PLAN, RUN, START, STOP
from snake_learning_ai.phase104_analysis import loop_details, source
from snake_learning_ai.phase104_media import mark_laps
from snake_learning_ai.phase104_report import match, sensitivity, BUDGETS


def test_extension_paths_and_counters():
    assert START==2_000_000 and STOP==3_000_000
    assert len(RUN.steps)==10 and RUN.steps[0]==2_100_000 and RUN.steps[-1]==STOP
    for i,name in enumerate(NAMES):
        assert phase103.old.config(name)["steps"]==1_000_000
        assert RUN.checkpoint(name,START)==phase103.checkpoint(name,START)
        assert RUN.checkpoint(name,STOP).is_relative_to(RUN.root)
        assert RUN.counters(i,START)["transitions"]==i*1_000_000
        assert RUN.counters(i,STOP)["transitions"]==(i+1)*1_000_000
    assert source(1_000_000)==phase103.old.ROOT
    assert source(2_000_000)==phase103.ROOT
    assert source(2_100_000)==RUN.root
    with pytest.raises(ValueError):
        RUN.checkpoint("AS2-A",START)


@pytest.mark.parametrize("key",["start","stop","reserve_mib","save_mib","checkpoint_interval"])
def test_rejects_incompatible_plan(key):
    with pytest.raises(AssertionError):
        phase103.Extension(RUN.root,{**PLAN,key:PLAN[key]-1},phase103)


def test_matching_keeps_trial_and_episode_together():
    def episode(name,seed,score,loop):
        return dict(policy=name,seed=seed,food_eaten=score,loop=loop)
    before = [episode("A",1,30,False),episode("B",1,10,True),
              episode("A",2,30,False),episode("B",2,0,True)]
    after = [episode("B",1,25,False),episode("A",2,0,True),
             episode("B",2,1,True),episode("A",1,32,False)]
    assert [(r["category"],r["delta"]) for r in match(before,after)]==[
        ("neither",2),("onset",-30),("resolved",15),("both",1)]
    with pytest.raises(AssertionError):
        list(match(before,after+[after[-1]]))


def test_sensitive_average_does_not_overwrite_primary():
    data,loops = [],[]
    for step,group in enumerate(BUDGETS):
        for trial in NAMES:
            for seed in (1,2):
                loop = seed==1 and step==1
                data.append(dict(policy=trial,group=group,seed=seed,food_eaten=0 if loop else 30,loop=loop))
                if loop:
                    loops.append(dict(group=group,trial=trial,seed=seed,opportunities=2,
                                      start=2,length=3,period=4,area=4,duration=398,mean_q=1.,mean_u=1.))
    stats,pairs,changes = sensitivity(data,loops)
    assert stats[1]["score"]==15 and stats[1]["nonloop_score"]==30 and stats[1]["loop_score"]==0
    assert stats[0]["loop_score"] is None
    assert len(pairs)==30 and changes[2]["contribution"]==-15
    assert changes[3]["n"]==0 and changes[3]["delta"] is None


def test_periodic_loop_counts_partial_laps_and_times_out():
    frames = []
    for i in [8,0,1,2,3,0,1,2,3,0]:
        branches = [dict(q=1.,u=1.,r=0,future=.99),dict(q=.9,u=.1,r=int(i==0),future=.1),
                    dict(q=-1.,u=None,r=-1,future=0.)]
        frames.append(dict(body=[i,10,11],direction=i%4,food=4,branches=branches,action=0))
    frames[-1]["branches"][0]["reason"]="no_food_limit"
    result,rows = loop_details("AS1-3M","AS1-B",3,frames)
    assert (result["start"],result["period"],result["area"],result["duration"])==(1,4,4,9)
    assert result["opportunities"]==3 and result["unique_opportunities"]==1
    assert [r["visits"] for r in rows]==[3,2,2,2]
    mark_laps(frames)
    assert "lap" not in frames[0] and frames[1]["lap"]==1 and frames[-1]["lap"]==3
    frames[-1]["action"]=2
    with pytest.raises(AssertionError):
        loop_details("AS1-3M","AS1-B",3,frames)


def test_reordered_body_is_not_a_spatial_repeat():
    a = dict(body=[1,2,3],food=8,direction=3)
    b = deepcopy(a)
    b["body"]=[1,3,2]
    with pytest.raises(ValueError):
        loop_details("AS1-3M","AS1-D",2,[a,b])


def test_censor_short_followup():
    arm = dict(survival=99,won=False,collision=False)
    assert followup(arm,100) is None and followup(arm,99)
    assert not followup(dict(arm,collision=True),100)
    assert followup(dict(arm,won=True),100)


def test_trailing_three_no_partial_or_future():
    curve = [dict(score=n) for n in (2,4,6,20)]
    moving(curve,3)
    assert [r["moving"] for r in curve]==[None,None,4,10]


def test_common_lengths_above_base_support():
    groups = {k:{70:dict(steps=n,tail=n)} for k,n in zip(BUDGETS,(3,5,6))}
    groups["Base"]={60:dict(steps=10,tail=2)}
    assert all(r["common"]==0 for r in standardize(groups,70))
    del groups["Base"]
    assert all(r["common"]==3 and r["tail"]==1 for r in standardize(groups,70))
