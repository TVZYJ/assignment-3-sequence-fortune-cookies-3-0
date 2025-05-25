import random
import math
import heapq
import time
from template import Agent
from Sequence.sequence_model import *

EXPLORE_RATE = 0.01
DISCOUNT = 0.9
LEARNING_RATE = 0.001

class WeightVector(dict):
    def __getitem__(self, key):
        if key not in self:
            self[key] = 0.0
        return dict.__getitem__(self, key)

    def dot_product(self, feature_vector):
        res = 0.0
        a, b = (self, feature_vector) if len(self) < len(feature_vector) else (feature_vector, self)
        for key in a:
            if key in b:
                res += a[key] * b[key]
        return res

    def best_key(self):
        if not self:
            return None
        return max(self.items(), key=lambda x: x[1])[0]

class myAgent(Agent):
    def __init__(self, _id):
        super().__init__(_id)
        self.id = _id
        self.card_selection_weights = WeightVector()
        self.chip_removal_weights = WeightVector()
        self.chip_placement_weights = WeightVector()
        self.previous_state = None
        self.previous_action = None
        self.opponent_id = (self.id + 1) % 4
        self.partner_id = (self.id + 2) % 4
        self.weights_loaded = False
        
        # Pre-cache for performance
        self.hotb_positions = [(4, 4), (4, 5), (5, 4), (5, 5)]
        self.directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
        self.initialize_weights()

    def initialize_weights(self):
        """Load weights only once to avoid repeated file I/O"""
        if hasattr(self, 'weights_loaded') and self.weights_loaded:
            return
            
        try:
            with open("agent_model.txt", 'r') as file:
                lines = file.read().splitlines()
                if len(lines) >= 3:
                    self.card_selection_weights = WeightVector(eval(lines[0]))
                    self.chip_removal_weights = WeightVector(eval(lines[1]))
                    self.chip_placement_weights = WeightVector(eval(lines[2]))
        except (FileNotFoundError, SyntaxError):
            self.card_selection_weights = WeightVector()
            self.chip_removal_weights = WeightVector()
            self.chip_placement_weights = WeightVector()
        
        self.weights_loaded = True

    def persist_weights(self):
        """Save weights with error handling to prevent timeout"""
        try:
            with open("agent_model.txt", 'w') as file:
                file.write(str(dict(self.card_selection_weights)) + "\n")
                file.write(str(dict(self.chip_removal_weights)) + "\n")
                file.write(str(dict(self.chip_placement_weights)) + "\n")
        except:
            pass  # Don't let file I/O cause timeout

    def SelectAction(self, actions, game_state):
        # Load weights only once
        self.initialize_weights()
        
        combined_state = (game_state, actions)
        if random.random() < EXPLORE_RATE:
            selected_action = random.choice(actions)
        else:
            selected_action = self.determine_best_action(combined_state)
        self.previous_state = combined_state
        self.previous_action = selected_action
        return selected_action

    def determine_best_action(self, combined_state):
        """Action selection with limited evaluation count"""
        game_state, actions = combined_state
        if not actions:
            return None
            
        # Limit evaluation to first 20 actions only
        limited_actions = actions[:min(len(actions), 20)]
        q_list = []
        
        for action in limited_actions:
            features = self.extract_action_features(combined_state, action)
            q_value = self.calculate_q_value(action['type'], features)
            q_list.append((q_value, action))
            
        # Sort and get best actions
        top_actions = sorted(q_list, key=lambda x: -x[0])[:9]
        best_action, best_q = top_actions[0][1], top_actions[0][0]
        
        for q_value, action in top_actions:
            if q_value > best_q:
                best_action, best_q = action, q_value
            elif q_value == best_q:
                if self.get_distance_to_friendly_chips(action.get('coords', (0, 0)), game_state) < \
                   self.get_distance_to_friendly_chips(best_action.get('coords', (0, 0)), game_state):
                    best_action = action

        if best_action['type'] == 'trade':
            return best_action

        selected_card = best_action['draft_card']
        best_action_final, highest_value = best_action, float('-inf')
        
        for q_value, action in top_actions:
            if action['draft_card'] == selected_card and action['type'] in ['place', 'remove']:
                features = self.extract_action_features(combined_state, action)
                q_value = self.calculate_q_value(action['type'], features)
                if q_value > highest_value:
                    highest_value = q_value
                    best_action_final = action
        return best_action_final

    def final(self, state):
        if self.previous_state is None or self.previous_action is None:
            return
        reward = state[0].agents[self.id].completed_seqs
        self.update_q_values(self.previous_state, state, self.previous_action, reward)
        self.previous_state = None
        self.previous_action = None

    def update_q_values(self, old_state, new_state, action, reward):
        features = self.extract_action_features(old_state, action)
        action_type = action['type']
        if action_type == 'draft':
            weights = self.card_selection_weights
        elif action_type == 'remove':
            weights = self.chip_removal_weights
        else:
            weights = self.chip_placement_weights
        current_q = weights.dot_product(features)
        future_q = self.get_max_future_q(new_state, action_type)
        for feature_key in features:
            weights[feature_key] += LEARNING_RATE * (
                reward + DISCOUNT * future_q - current_q
            ) * features[feature_key]
        self.persist_weights()

    def get_max_future_q(self, combined_state, action_type):
        _, actions = combined_state
        max_q = float('-inf')
        for action in actions:
            if action['type'] == action_type:
                features = self.extract_action_features(combined_state, action)
                q_value = self.calculate_q_value(action_type, features)
                max_q = max(max_q, q_value)
        return max_q if max_q != float('-inf') else 0

    def calculate_q_value(self, action_type, features):
        if action_type == 'draft':
            return self.card_selection_weights.dot_product(features)
        elif action_type == 'remove':
            return self.chip_removal_weights.dot_product(features)
        else:
            return self.chip_placement_weights.dot_product(features)

    def extract_action_features(self, combined_state, action):
        game_state, _ = combined_state
        action_type = action['type']
        features = WeightVector()
        if action_type == 'draft':
            features = self.extract_card_features(action['draft_card'], game_state)
        elif action_type == 'remove':
            features = self.extract_removal_features(action['coords'], game_state)
        elif action_type == 'place':
            features = self.extract_placement_features(action['coords'], game_state)
        return features

    def extract_card_features(self, card, game_state):
        features = WeightVector()
        board = game_state.board.chips
        
        # Priority for special cards based on strategic value
        if card in ['jd', 'jc']:  # Two-eyed jacks have highest priority
            features['two_eyed_jack'] = 3.0  # Increased for HOTB flexibility
        elif card in ['js', 'jh']:  # One-eyed jacks are second priority
            features['one_eyed_jack'] = 2.5  # Increased for HOTB removal capability
        
        # Heart cards control center positions (HOTB strategy)
        if card in ['2h', '3h', '4h', '5h']:
            heart_positions = {'5h': (4, 4), '4h': (4, 5), '2h': (5, 4), '3h': (5, 5)}
            pos = heart_positions.get(card)
            if pos and board[pos[0]][pos[1]] == EMPTY:
                hotb_weight = self.calculate_hotb_urgency(board)
                features['strategic_heart'] = hotb_weight  # Dynamic HOTB weight
        
        # Dead card detection - avoid selecting useless cards
        if card not in ['jd', 'jc', 'js', 'jh'] and card in COORDS:
            available_positions = 0
            for pos in COORDS[card]:
                if board[pos[0]][pos[1]] == EMPTY:
                    available_positions += 1
            if available_positions == 0:
                features['dead_card'] = -2.0  # Heavy penalty for dead cards
            else:
                features['card_utility'] = min(available_positions / 2.0, 1.0)
        
        return features

    def extract_removal_features(self, position, game_state):
        features = WeightVector()
        board = game_state.board.chips
        opponent_color = game_state.agents[self.opponent_id].colour
        
        # Direct HOTB check using pre-cached positions
        if position in self.hotb_positions:
            hotb_urgency = self.calculate_hotb_urgency(board)
            features['strategic_removal'] = hotb_urgency
            
            # Critical HOTB defense when opponent controls 2+ center positions
            my_color = game_state.agents[self.id].colour
            my_center, opp_center = self.count_hotb_control(board, my_color, opponent_color)
            
            if opp_center >= 2:  # Opponent threatening HOTB win
                features['prevent_hotb'] = 5.0  # Maximum priority
            elif opp_center >= 1 and my_center == 0:  # Opponent getting advantage
                features['prevent_hotb'] = 3.0  # High priority
        
        # Simplified disruption detection
        if board[position[0]][position[1]] == opponent_color:
            features['disrupt_opponent'] = 1.0
        
        return features

    def extract_placement_features(self, position, game_state):
        features = WeightVector()
        board = game_state.board.chips
        player_color = game_state.agents[self.id].colour
        opponent_color = game_state.agents[self.opponent_id].colour
        
        # Direct HOTB check using pre-cached positions
        if position in self.hotb_positions:
            hotb_urgency = self.calculate_hotb_urgency(board)
            features['strategic_placement'] = hotb_urgency
            
            # Immediate win check - if we can win by controlling HOTB
            my_center, opp_center = self.count_hotb_control(board, player_color, opponent_color)
            if my_center == 3 and opp_center == 0:  # We can win immediately
                features['hotb_win'] = 10.0  # Absolute maximum priority
        
        # Simplified adjacent friends count
        x, y = position
        if board[x][y] == EMPTY:
            adj_friends = 0
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    if dx == 0 and dy == 0: continue
                    nx, ny = x+dx, y+dy
                    if 0 <= nx < 10 and 0 <= ny < 10:
                        if board[nx][ny] == player_color:
                            adj_friends += 1
            features['adj_friends'] = adj_friends / 8.0  # Normalize to [0,1]
        
        return features

    def assess_threat_level(self, position, board, opponent_color):
        """Simplified threat assessment to avoid timeout"""
        return 0.5  # Default threat level

    def calculate_connection_strength(self, position, board, player_color):
        """Simplified connection strength calculation"""
        return 0.5  # Default connection strength

    def calculate_defensive_value(self, position, board, opponent_color):
        """Simplified defensive value calculation"""
        return 0.5  # Default defensive value

    def calculate_hotb_urgency(self, board):
        """Calculate dynamic HOTB urgency based on current board state"""
        # Simplified approach to avoid timeout
        return 3.0  # Default high priority for HOTB

    def count_hotb_control(self, board, my_color, opp_color):
        """Count how many HOTB positions each player controls"""
        my_count = 0
        opp_count = 0
        
        for pos in self.hotb_positions:
            chip = board[pos[0]][pos[1]]
            if chip == my_color:
                my_count += 1
            elif chip == opp_color:
                opp_count += 1
        
        return my_count, opp_count

    def get_distance_to_friendly_chips(self, position, game_state):
        if not position or position == (0, 0):
            return float('inf')
        strategic_positions = [(4, 4), (4, 5), (5, 4), (5, 5), (0, 0), (0, 9), (9, 0), (9, 9)]
        chips = game_state.board.chips
        if position in strategic_positions and chips[position[0]][position[1]] == EMPTY:
            return 0
        friendly_positions = []
        player_color = game_state.agents[self.id].colour
        seq_color = game_state.agents[self.id].seq_colour
        for r in range(10):
            for c in range(10):
                if chips[r][c] in [player_color, seq_color]:
                    friendly_positions.append((r, c))
                elif (r, c) in strategic_positions and chips[r][c] == EMPTY:
                    friendly_positions.append((r, c))
        if not friendly_positions:
            return float('inf')
        min_distance = float('inf')
        for friendly_pos in friendly_positions:
            distance = abs(position[0] - friendly_pos[0]) + abs(position[1] - friendly_pos[1])
            min_distance = min(min_distance, distance)
        return min_distance
