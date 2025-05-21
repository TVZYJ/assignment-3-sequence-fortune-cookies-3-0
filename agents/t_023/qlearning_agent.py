from template import Agent
import random, json, os
from copy import deepcopy
from Sequence.sequence_model import SequenceGameRule as GameRule

# Configurations
ALPHA = 0.5        # Learning rate
GAMMA = 0.9        # Discount factor
EPSILON = 0.1      # Exploration chance
LEARNING = True
WEIGHTS_PATH = "./agents/t_023/q_weights.json"

# Feature keys
FEATURES = [
    "center_control",
    "ally_chain",
    "block_enemy",
    "combo_success",
    "joker_used"
]

class myAgent(Agent):
    def __init__(self, _id):
        super().__init__(_id)
        self.id = _id
        self.rule = GameRule(2)
        self.weights = self.load_weights()
        self.prev_state = None
        self.prev_action = None

    def SelectAction(self, actions, game_state):
        if self.prev_state and self.prev_action:
            reward = game_state.agents[self.id].completed_seqs
            self.update_weights(self.prev_state, self.prev_action, reward, game_state)

        chosen_action = self.choose_action(actions, game_state)
        self.prev_state = deepcopy(game_state)
        self.prev_action = chosen_action
        return chosen_action

    def choose_action(self, actions, state):
        if random.random() < EPSILON:
            return random.choice(actions)

        evaluations = []
        for act in actions:
            feat = self.get_features(state, act)
            q_val = sum(self.weights[f] * feat[f] for f in FEATURES)
            evaluations.append((q_val, act))

        max_q = max(evaluations)[0]
        top_actions = [a for q, a in evaluations if q == max_q]
        return random.choice(top_actions)

    def get_features(self, state, action):
        feat = {f: 0.0 for f in FEATURES}
        if action["type"] != "place" or not action.get("coords"):
            return feat

        r, c = action["coords"]
        board = deepcopy(state.board.chips)
        me = state.agents[self.id]
        foe = state.agents[1 - self.id]
        board[r][c] = me.colour

        # Feature: center occupation
        feat["center_control"] = sum(1 for x, y in [(4,4), (4,5), (5,4), (5,5)] if board[x][y] == me.colour) / 4.0

        # Feature: potential friendly connections
        feat["ally_chain"] = self.calc_chain(board, r, c, me.colour)

        # Feature: threat blocking
        feat["block_enemy"] = self.calc_chain(board, r, c, foe.colour)

        # Feature: instant combo
        result, _ = self.rule.checkSeq(board, me, (r, c))
        if result and result.get("num_seq", 0) >= 1:
            feat["combo_success"] = 1.0

        # Feature: joker boost
        if action.get("play_card") in ["jd", "jc"]:
            feat["joker_used"] = 1.0

        return feat

    def calc_chain(self, board, r, c, color):
        directions = [(0,1), (1,0), (1,1), (1,-1)]
        longest = 0
        for dx, dy in directions:
            count = 0
            for i in range(1,5):
                nr, nc = r + dx*i, c + dy*i
                if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == color:
                    count += 1
                else:
                    break
            for i in range(1,5):
                nr, nc = r - dx*i, c - dy*i
                if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == color:
                    count += 1
                else:
                    break
            longest = max(longest, count)
        return longest / 8.0

    def update_weights(self, old_state, action, reward, new_state):
        if not LEARNING:
            return

        prev_feats = self.get_features(old_state, action)
        pred_val = sum(self.weights[f] * prev_feats[f] for f in FEATURES)

        next_actions = self.rule.getLegalActions(new_state, self.id)
        if next_actions:
            next_qs = [sum(self.weights[f] * self.get_features(new_state, a)[f] for f in FEATURES) for a in next_actions]
            target = reward + GAMMA * max(next_qs)
        else:
            target = reward

        delta = target - pred_val
        for f in FEATURES:
            self.weights[f] += ALPHA * delta * prev_feats[f]

        self.save_weights()

    def load_weights(self):
        if os.path.exists(WEIGHTS_PATH):
            with open(WEIGHTS_PATH, "r") as f:
                return json.load(f)
        return {f: 0.0 for f in FEATURES}

    def save_weights(self):
        with open(WEIGHTS_PATH, "w") as f:
            json.dump(self.weights, f)
