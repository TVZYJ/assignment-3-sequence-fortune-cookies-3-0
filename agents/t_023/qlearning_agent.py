import random
import json
import os
from template import Agent
from Sequence.sequence_model import *
import math

ALPHA = 0.01  # learning rate
GAMMA = 0.9   # discount factor
EPSILON = 0.1 # exploration rate

class AdvancedDict(dict):
    def __getitem__(self, idx):
        self.setdefault(idx, 0.0)
        return dict.__getitem__(self, idx)

    def __mul__(self, y):
        sum = 0
        x = self
        if len(x) > len(y): x, y = y, x
        for key in x:
            if key in y:
                sum += x[key] * y[key]
        return sum

class myAgent(Agent):
    def __init__(self, _id):
        super().__init__(_id)
        self.id = _id
        self.weights = {
            "draft": AdvancedDict(),
            "remove": AdvancedDict(),
            "place": AdvancedDict()
        }
        self.lastState = None
        self.lastAction = None
        self.load_weights()

    def SelectAction(self, actions, game_state):
        if random.random() < EPSILON:
            action = random.choice(actions)
        else:
            action = self.get_best_action(actions, game_state)
        self.lastState = (game_state, actions)
        self.lastAction = action
        return action

    def get_best_action(self, actions, game_state):
        max_q = float('-inf')
        best_action = random.choice(actions)
        for action in actions:
            q = self.get_q_value((game_state, actions), action)
            if q > max_q:
                max_q = q
                best_action = action
        return best_action

    def get_q_value(self, state, action):
        features = self.extract_features(state, action)
        action_type = action['type']
        return self.weights[action_type] * features

    def extract_features(self, state, action):
        game_state, _ = state
        chips = game_state.board.chips
        x, y = action.get('coords', (0, 0))
        features = AdvancedDict()
        
        if action['type'] == 'draft':
            card = action['draft_card']
            if card in ['jd', 'jc']: features['joker'] = 1
            elif card in ['js', 'jh']: features['one-eyed'] = 1
        elif action['type'] == 'remove':
            opp_color = game_state.agents[(self.id + 1) % 4].colour
            if chips[x][y] == opp_color:
                features['remove-opponent'] = 1
        elif action['type'] == 'place':
            color = game_state.agents[self.id].colour
            chips[x][y] = color
            seq_info = self.checkSeq(chips, game_state.agents[self.id], (x, y))
            chips[x][y] = EMPTY
            features['new-seq'] = seq_info[0]
            features['chip-contrib'] = seq_info[1]

        return features

    def update(self, reward, next_state):
        if not self.lastState or not self.lastAction:
            return

        prev_features = self.extract_features(self.lastState, self.lastAction)
        action_type = self.lastAction['type']
        
        future_q = max([self.get_q_value(next_state, a) for a in next_state[1]]) if next_state else 0
        target = reward + GAMMA * future_q
        prediction = self.weights[action_type] * prev_features

        for f in prev_features:
            self.weights[action_type][f] += ALPHA * (target - prediction) * prev_features[f]

        self.save_weights()

    def final(self, state):
        reward = self.compute_reward(state)
        self.update(reward, None)

    def compute_reward(self, state):
        return state[0].agents[self.id].completed_seqs

    def load_weights(self):
        if os.path.exists("QlearnWeight.txt"):
            with open("QlearnWeight.txt", "r") as f:
                lines = f.read().splitlines()
                if len(lines) == 3:
                    self.weights["draft"] = AdvancedDict(eval(lines[0]))
                    self.weights["remove"] = AdvancedDict(eval(lines[1]))
                    self.weights["place"] = AdvancedDict(eval(lines[2]))

    def save_weights(self):
        with open("QlearnWeight.txt", "w") as f:
            f.write(str(dict(self.weights["draft"])) + "\n")
            f.write(str(dict(self.weights["remove"])) + "\n")
            f.write(str(dict(self.weights["place"])) + "\n")

    def checkSeq(self, chips, player_state, coord):
        clr = player_state.colour
        sclr = player_state.seq_colour
        for r, c in COORDS['jk']:
            chips[r][c] = clr
        num_seq = 0
        chip_contrib = 0
        for seq in [[(0,1)], [(1,0)], [(1,1)], [(1,-1)]]:
            count = 0
            for dx, dy in seq:
                for i in range(-4, 5):
                    nx, ny = coord[0]+i*dx, coord[1]+i*dy
                    if 0<=nx<10 and 0<=ny<10 and chips[nx][ny] in [clr, sclr]:
                        count += 1
            if count >= 5:
                num_seq += 1
                chip_contrib += count
        for r, c in COORDS['jk']:
            chips[r][c] = JOKER
        return num_seq, chip_contrib
