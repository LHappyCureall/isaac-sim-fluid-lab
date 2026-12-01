import json
from pathlib import Path
import tempfile
import unittest

from hockey_learning import ACTIONS, BASE, CONTEXTS, HumanJournal, PointLearner


class PointLearningTest(unittest.TestCase):
    def defaults(self):
        return dict.fromkeys((*CONTEXTS, "serve_guard_right"),BASE)

    def test_abort_and_no_action_are_neutral(self):
        learner=PointLearner(self.defaults())
        for outcome, action, opponent in [("aborted",BASE,"human"),("win",None,"human"),("loss",BASE,"scripted")]:
            learner.observe(dict(schema=1,context="serve",action=action,outcome=outcome,opponent=opponent))
        self.assertEqual(sum(n for w,n in learner.counts.values()),0)

    def test_observed_wins_change_preference_and_survive_restart(self):
        with tempfile.TemporaryDirectory() as temp:
            learner=PointLearner(self.defaults())
            log=HumanJournal(temp,learner)
            for i,action in enumerate([BASE]*4+["left_fast"]*4):
                row=dict(schema=1,point=i,context="serve_guard_right",action=action,
                         opponent="human",outcome="loss" if action==BASE else "win")
                log.finish(row)
                learner.observe(row)
            log.close()
            self.assertEqual(learner.select("serve_guard_right"),("left_fast","exploit"))
            replay=PointLearner(self.defaults())
            log2=HumanJournal(temp,replay)
            log2.close()
            self.assertEqual(replay.select("serve_guard_right"),("left_fast","exploit"))
            self.assertEqual(replay.select("center"),(BASE,"exploit"))

    def test_fourth_scored_visit_explores(self):
        l=PointLearner(self.defaults())
        for _ in range(3):
            l.observe(dict(schema=1,point=1,context="serve",action=BASE,opponent="human",outcome="win"))
        action,why=l.select("serve")
        self.assertEqual(why,"explore")
        self.assertIn(action,ACTIONS)
        self.assertNotEqual(action,BASE)

    def test_two_losses_switch_lane_across_openings_and_replay(self):
        with tempfile.TemporaryDirectory() as temp:
            learner = PointLearner(self.defaults())
            log = HumanJournal(temp, learner)
            for ctx, outcome in [("center", "win"), ("center", "win"),
                                 ("center", "loss"), ("serve", "loss")]:
                row = dict(schema=1, context=ctx, action=BASE, opponent="human", outcome=outcome)
                log.finish(row)
                learner.observe(row)
            log.close()
            replay = PointLearner(self.defaults())
            log = HumanJournal(temp, replay)
            log.close()
            for model in (learner, replay):
                self.assertEqual(model.select("serve"), ("left_normal", "explore_after_losses"))
                self.assertEqual(model.select("center"), ("left_fast", "explore"))
                self.assertEqual(model.counts["serve", BASE], [0, 1])
                self.assertEqual(model.counts["center", BASE], [2, 3])

    def test_only_credited_losses_trigger_and_a_scored_win_clears_them(self):
        learner = PointLearner(self.defaults())
        def observe(action, outcome, opponent="human"):
            learner.observe(dict(schema=1, context="serve", action=action, opponent=opponent, outcome=outcome))

        observe(BASE, "loss")
        observe(BASE, "loss", "scripted")
        observe(None, "loss")
        observe(BASE, "dead")
        self.assertEqual(learner.select("center"), (BASE, "exploit"))
        observe("right_fast", "loss")
        self.assertEqual(learner.select("center"), (BASE, "exploit"))
        observe(BASE, "loss")
        observe(BASE, "aborted")
        observe(BASE, "loss")
        self.assertEqual(learner.select("center"), ("left_normal", "explore_after_losses"))
        observe("left_normal", "win")
        self.assertEqual(learner.select("center"), (BASE, "exploit"))
