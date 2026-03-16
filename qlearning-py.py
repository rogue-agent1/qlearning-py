#!/usr/bin/env python3
"""Q-learning for grid world."""
import sys,random
from collections import defaultdict

class GridWorld:
    def __init__(self,rows=4,cols=4,goal=(3,3),walls=None):
        self.rows=rows;self.cols=cols;self.goal=goal;self.walls=walls or set()
    def reset(self):self.pos=(0,0);return self.pos
    def step(self,action):
        dr,dc=[(-1,0),(1,0),(0,-1),(0,1)][action]
        nr,nc=self.pos[0]+dr,self.pos[1]+dc
        if 0<=nr<self.rows and 0<=nc<self.cols and (nr,nc) not in self.walls:
            self.pos=(nr,nc)
        done=self.pos==self.goal;reward=1.0 if done else -0.01
        return self.pos,reward,done

class QLearning:
    def __init__(self,actions=4,lr=0.1,gamma=0.99,eps=0.1,seed=42):
        self.Q=defaultdict(lambda:[0.0]*actions);self.actions=actions
        self.lr=lr;self.gamma=gamma;self.eps=eps;self.rng=random.Random(seed)
    def select(self,state):
        if self.rng.random()<self.eps:return self.rng.randint(0,self.actions-1)
        return max(range(self.actions),key=lambda a:self.Q[state][a])
    def update(self,s,a,r,s2,done):
        target=r if done else r+self.gamma*max(self.Q[s2])
        self.Q[s][a]+=self.lr*(target-self.Q[s][a])

def train(episodes=500,seed=42):
    env=GridWorld();agent=QLearning(seed=seed)
    for ep in range(episodes):
        s=env.reset()
        for _ in range(100):
            a=agent.select(s);s2,r,done=env.step(a);agent.update(s,a,r,s2,done)
            if done:break
            s=s2
    return agent

def main():
    if len(sys.argv)>1 and sys.argv[1]=="--test":
        agent=train(1000)
        # Test: greedy policy should reach goal
        env=GridWorld();s=env.reset();steps=0
        for _ in range(50):
            a=max(range(4),key=lambda a:agent.Q[s][a])
            s,r,done=env.step(a);steps+=1
            if done:break
        assert done,f"Didn't reach goal in 50 steps, at {s}"
        assert steps<=10,f"Took {steps} steps (optimal ~6)"
        print("All tests passed!")
    else:
        agent=train();print(f"Q-table size: {len(agent.Q)} states")
if __name__=="__main__":main()
