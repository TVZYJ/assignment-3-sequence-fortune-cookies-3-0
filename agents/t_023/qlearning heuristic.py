import random
import time
import pickle
import os
from collections import defaultdict
from template import Agent
from Sequence.sequence_model import SequenceGameRule as GameRule, COORDS
from Sequence.sequence_utils import EMPTY

class myAgent(Agent):
    """Agent with tabular Q-learning plus fast heuristic fallback."""
    def __init__(self, _id):
        super().__init__(_id)
        self.id = _id
        self.rule = GameRule(2)
        self.time_limit = 0.95

        # Q-Learning parameters
        self.learning_rate   = 0.1
        self.discount_factor = 0.95
        self.epsilon         = 0.1
        self.epsilon_decay   = 0.995
        self.min_epsilon     = 0.01

        # Q-table and visitation counts
        self.q_table = defaultdict(lambda: defaultdict(float))
        self.state_action_counts = defaultdict(lambda: defaultdict(int))
        self.last_state  = None
        self.last_action = None

        # Heuristic feature weights (for offline analysis or future hybrid use)
        self.feature_weights = {
            'sequence_potential': 100,
            'center_control':     80,
            'threat_creation':    90,
            'threat_blocking':    95,
            'position_value':     60,
            'card_efficiency':    70,
            'opponent_disruption':85
        }

        self.model_file = "qlearning_model.pkl"
        self._load_model()

    def _load_model(self):
        """Load Q-table, feature weights, and epsilon from disk if present."""
        if os.path.exists(self.model_file):
            try:
                with open(self.model_file, 'rb') as f:
                    data = pickle.load(f)
                    self.q_table = defaultdict(lambda: defaultdict(float), data.get('q_table', {}))
                    self.feature_weights = data.get('weights', self.feature_weights)
                    self.epsilon = data.get('epsilon', self.epsilon)
                print(f"Loaded Q-Learning model: {len(self.q_table)} states")
            except:
                print("Failed to load model, using defaults")

    def _save_model(self):
        """Persist Q-table, feature weights, and epsilon to disk."""
        try:
            data = {
                'q_table': dict(self.q_table),
                'weights': self.feature_weights,
                'epsilon': self.epsilon
            }
            with open(self.model_file, 'wb') as f:
                pickle.dump(data, f)
        except:
            pass

    def SelectAction(self, actions, game_state):
        """Main action selection:
        1) immediate win
        2) block opponent's HOTB
        3) ε-greedy Q-table
        """
        start = time.time()

        # 1) Immediate winning move
        for a in actions:
            if self.is_winning_move_fast(game_state, a):
                return a

        # 2) Critical HOTB block
        block = self.find_critical_blocks_fast(game_state, actions)
        if block:
            return block

        # 3) ε-greedy on Q-table
        state = self._encode_state(game_state)
        if random.random() < self.epsilon:
            choice = random.choice(actions)
        else:
            # pick action with max Q
            best_q, choice = -float('inf'), None
            for a in actions:
                key = self.get_action_key(a)
                q   = self.q_table[state][key]
                if q > best_q:
                    best_q, choice = q, a
            if choice is None:
                choice = random.choice(actions)

        # store for TD update
        self.last_state  = state
        self.last_action = choice
        return choice

    def final(self, state):
        """At end of episode, update Q-table with final reward and save."""
        if self.last_state is None or self.last_action is None:
            return
        reward = state[0].agents[self.id].completed_seqs
        next_state = self._encode_state(state[0])
        self.update_q_value(self.last_state, self.get_action_key(self.last_action), reward, next_state)
        self._save_model()
        self.last_state, self.last_action = None, None

    def update_q_value(self, state, action_key, reward, next_state):
        """Perform a standard Q-learning update."""
        current_q = self.q_table[state][action_key]
        max_next_q = 0
        if next_state in self.q_table:
            max_next_q = max(self.q_table[next_state].values() or [0])
        new_q = current_q + self.learning_rate * (reward + self.discount_factor * max_next_q - current_q)
        self.q_table[state][action_key] = new_q
        self.state_action_counts[state][action_key] += 1

        # decay ε
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

    def is_winning_move_fast(self, game_state, action):
        """Fast check if placing in the HOTB centers wins immediately."""
        if action.get('type') != 'place':
            return False
        r, c = action.get('coords', (None, None))
        if r is None:
            return False
        centers = [(4,4), (4,5), (5,4), (5,5)]
        if (r, c) in centers:
            board = game_state.board.chips
            my_col = game_state.agents[self.id].colour
            if sum(1 for x,y in centers if board[x][y] == my_col) >= 3:
                return True
        return False

    def find_critical_blocks_fast(self, game_state, actions):
        """Fast block if opponent has ≥3 HOTB center chips."""
        opp_col = game_state.agents[1-self.id].colour
        board = game_state.board.chips
        centers = [(4,4), (4,5), (5,4), (5,5)]
        if sum(1 for r,c in centers if board[r][c] == opp_col) >= 3:
            for a in actions:
                if a.get('type') == 'place':
                    r, c = a['coords']
                    if (r,c) in centers and board[r][c] == EMPTY:
                        return a
        return None

    def _encode_state(self, game_state):
        """Hashable state: board configuration + completed sequences."""
        board_tuple = tuple(map(tuple, game_state.board.chips))
        seq_count   = game_state.agents[self.id].completed_seqs
        return (board_tuple, seq_count)

    def get_action_key(self, action):
        """Unique key for any action in the Q-table."""
        return (
            action.get('type'),
            action.get('play_card'),
            action.get('draft_card'),
            action.get('coords')
        )

    def evaluate_action_simple(self, action, game_state):
        """Simple heuristic fallback (unused in current flow)."""
        score = 0
        board = game_state.board.chips
        my_col = game_state.agents[self.id].colour

        if action.get('type') == 'place':
            r, c = action['coords']
            centers = [(4,4), (4,5), (5,4), (5,5)]
            if (r,c) in centers:
                score += 1000
            dist = abs(r - 4.5) + abs(c - 4.5)
            score += max(0, 50 - dist * 5)
            for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
                cnt = 1
                nr, nc = r + dr, c + dc
                if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == my_col:
                    cnt += 1
                nr, nc = r - dr, c - dc
                if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == my_col:
                    cnt += 1
                if cnt >= 3:
                    score += 200
                elif cnt >= 2:
                    score += 50

        elif action.get('type') == 'trade':
            if action.get('draft_card') in ['jd', 'jc', 'jh', 'js']:
                score += 100

    def select_action_fast(self, actions, game_state, turn_start):
        best_action = None
        best_score = float('-inf')
        
        for action in actions:
            if time.time() - turn_start > 0.8:  
                break
                
            score = self.evaluate_action_simple(action, game_state)
            if score > best_score:
                best_score = score
                best_action = action
        
        return best_action if best_action else actions[0]
        return score
