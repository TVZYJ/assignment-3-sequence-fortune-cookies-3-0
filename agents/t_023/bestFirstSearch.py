from template import Agent
from Sequence.sequence_model import SequenceGameRule
import random
import time
import heapq


class myAgent(Agent):
    def __init__(self, _id):
        super().__init__(_id)
        self.id = _id
        self.rule = SequenceGameRule(2)
        self.max_time = 0.9
        self.branching_limit = 10  # maximum to expand 10 next actions 

    def evaluate(self, state):
        agent_state = state.agents[self.id]
        score = agent_state.completed_seqs * 100

        heart_coords = [(4, 4), (4, 5), (5, 4), (5, 5)]
        my_color = agent_state.colour
        board = state.board.chips
        heart = [board[r][c] for r, c in heart_coords]
        if all(chip == my_color or chip == agent_state.seq_colour for chip in heart):
            score += 1000
        return score

    def SelectAction(self, actions, rootstate):
        start_time = time.time()
        scored = []

        # use current statet to  score all the possible next actions 
        for action in actions:
            try:
                simulated_state = self.rule.generateSuccessor(rootstate, action, self.id)
                score = self.evaluate(simulated_state)
                scored.append((-score, action))  # the bigger negative, the more priority
            except Exception:
                continue

            if time.time() - start_time > self.max_time:
                break

        if not scored:
            return random.choice(actions)

        # use heapq to get the highest score action 
        heapq.heapify(scored)
        top_k = heapq.nsmallest(self.branching_limit, scored)
        return top_k[0][1]
