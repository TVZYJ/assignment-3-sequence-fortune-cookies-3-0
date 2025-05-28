import random
import math
import heapq
import time
import os
import pickle
from collections import defaultdict
from template import Agent
from Sequence.sequence_model import SequenceGameRule as GameRule, COORDS
from Sequence.sequence_utils import EMPTY

# Exploration and learning parameters
EXPLORE_RATE = 0.1
DISCOUNT     = 0.95
LEARNING_RATE = 0.1

class WeightVector(dict):
    """A sparse weight vector that defaults missing keys to 0.0."""
    def __getitem__(self, key):
        if key not in self:
            self[key] = 0.0
        return dict.__getitem__(self, key)

    def dot(self, features):
        """Compute dot product with another feature dict."""
        total = 0.0
        smaller, larger = (self, features) if len(self) < len(features) else (features, self)
        for k, v in smaller.items():
            if k in larger:
                total += v * larger[k]
        return total

class myAgent(Agent):
    def __init__(self, _id):
        super().__init__(_id)
        self.id = _id
        self.rule = GameRule(2)
        self.time_limit = 0.95

        # Three separate weight vectors for different action types
        self.draft_weights   = WeightVector()
        self.place_weights   = WeightVector()
        self.remove_weights  = WeightVector()

        # For temporal-difference updates
        self.prev_state      = None
        self.prev_action     = None

        # Pre-cached HOTB (hot-4) positions and directions
        self.hotb_positions  = [(4,4),(4,5),(5,4),(5,5)]
        self.directions      = [(1,0),(0,1),(1,1),(1,-1)]

        self._load_weights()

    def _load_weights(self):
        """Load saved weights from disk if available."""
        try:
            with open("agent_model.pkl","rb") as f:
                data = pickle.load(f)
                self.draft_weights  = WeightVector(data.get('draft', {}))
                self.place_weights  = WeightVector(data.get('place', {}))
                self.remove_weights = WeightVector(data.get('remove', {}))
        except:
            # if file missing or corrupted, start fresh
            pass

    def _save_weights(self):
        """Persist weights to disk."""
        try:
            data = {
                'draft':  dict(self.draft_weights),
                'place':  dict(self.place_weights),
                'remove': dict(self.remove_weights),
            }
            with open("agent_model.pkl","wb") as f:
                pickle.dump(data, f)
        except:
            pass

    def SelectAction(self, actions, game_state):
        """Choose an action (ε-greedy) and remember it for learning."""
        # ε-greedy exploration
        if random.random() < EXPLORE_RATE:
            choice = random.choice(actions)
        else:
            choice = self._best_action(actions, game_state)

        # store for TD update
        self.prev_state  = self._encode_state(game_state, actions)
        self.prev_action = choice
        return choice

    def _encode_state(self, game_state, actions):
        """A simple encoding; you can augment as needed."""
        return (tuple(map(tuple, game_state.board.chips)), game_state.agents[self.id].hand)

    def _best_action(self, actions, game_state):
        """Evaluate each action with its feature weights and pick the best."""
        best, best_q = None, -math.inf
        for action in actions:
            feat = self._extract_features(action, game_state)
            w   = self._weights_for(action['type'])
            q   = w.dot(feat)
            if q > best_q:
                best_q, best = q, action
        return best if best is not None else random.choice(actions)

    def final(self, state):
        """Called at end of episode: do one last TD update, then save."""
        if self.prev_state is None or self.prev_action is None:
            return
        reward = state[0].agents[self.id].completed_seqs
        self._td_update(self.prev_state, self._encode_state(state[0], state[1]), self.prev_action, reward)
        self._save_weights()
        self.prev_state, self.prev_action = None, None

    def _td_update(self, s0, s1, action, reward):
        """Temporal-Difference update of weights."""
        w      = self._weights_for(action['type'])
        feat0  = self._extract_features(action, s0[0])
        q0     = w.dot(feat0)

        # estimate max future Q
        max_q1 = 0.0
        for a in s1[1]:
            if a['type'] == action['type']:
                f1 = self._extract_features(a, s1[0])
                max_q1 = max(max_q1, w.dot(f1))

        td_err = reward + DISCOUNT * max_q1 - q0
        # gradient ascent on weights
        for f, val in feat0.items():
            w[f] += LEARNING_RATE * td_err * val

    def _weights_for(self, action_type):
        if action_type == 'trade':
            return self.draft_weights
        elif action_type == 'remove':
            return self.remove_weights
        else:
            return self.place_weights

    def _extract_features(self, action, game_state):
        """Dispatch to the right feature extractor."""
        typ = action.get('type')
        if typ == 'trade':
            return self._features_trade(action, game_state)
        elif typ == 'place':
            return self._features_place(action['coords'], game_state)
        elif typ == 'remove':
            return self._features_remove(action['coords'], game_state)
        else:
            return {}

    def _features_trade(self, action, game_state):
        """Features for card drafting (trade)."""
        fv = WeightVector()
        draft = action.get('draft_card','')
        # Jack values
        if draft in ['jd','jc']:
            fv['two_eyed_jack'] = 3.0
        elif draft in ['jh','js']:
            fv['one_eyed_jack'] = 2.5

        # dead-card penalty
        if draft not in COORDS or all(game_state.board.chips[r][c]!=EMPTY for r,c in COORDS.get(draft,[])):
            fv['dead_card'] = -2.0
        return fv

    def _features_place(self, coords, game_state):
        """Features for chip placement."""
        fv = WeightVector()
        board  = game_state.board.chips
        colour = game_state.agents[self.id].colour
        opp    = game_state.agents[1-self.id].colour
        r,c    = coords

        # HOTB center urgency
        if (r,c) in self.hotb_positions:
            fv['hotb_urgency'] = 1.0

        # potential sequences
        fv['sequence_potential'] = self._calc_sequence_potential(r,c,board,colour)

        # threat creation
        fv['threat_creation'] = self._calc_threats(r,c,board,colour)

        # block opponent
        fv['threat_blocking'] = self._calc_threats(r,c,board,opp)

        # position value (proximity to center)
        fv['pos_value'] = max(0, 5 - (abs(r-4.5)+abs(c-4.5)))

        return fv

    def _features_remove(self, coords, game_state):
        """Features for chip removal."""
        fv = WeightVector()
        board  = game_state.board.chips
        opp    = game_state.agents[1-self.id].colour
        r,c    = coords

        if board[r][c] == opp:
            fv['disrupt'] = 1.0
            # count how many lines of length ≥4 are broken
            for dr,dc in self.directions:
                if self._count_line(board, r, c, dr, dc, opp) >= 4:
                    fv['break_line'] = fv.get('break_line',0)+1
        return fv

    def _calc_sequence_potential(self, r, c, board, colour):
        """Count possible 5-in-a-row windows where you could grow a sequence."""
        count = 0
        for dr,dc in self.directions:
            for off in range(-4,1):
                window = [(r+dr*(off+i), c+dc*(off+i)) for i in range(5)]
                if all(0<=x<10 and 0<=y<10 for x,y in window):
                    vals = [board[x][y] for x,y in window]
                    if vals.count(colour)>=2 and vals.count(EMPTY)>=1:
                        count += 1
        return count

    def _calc_threats(self, r, c, board, colour):
        """Check how many 4-in-a-row threats you'd create by placing at (r,c)."""
        threats = 0
        board[r][c] = colour
        for dr,dc in self.directions:
            if self._count_line(board, r, c, dr, dc, colour) >= 4:
                threats += 1
        board[r][c] = EMPTY
        return threats

    def _count_line(self, board, r, c, dr, dc, colour):
        """Count continuous line length in both directions."""
        cnt = 1
        for step in (1, -1):
            for i in range(1,5):
                x,y = r+dr*i*step, c+dc*i*step
                if 0<=x<10 and 0<=y<10 and board[x][y]==colour:
                    cnt += 1
                else:
                    break
        return cnt
