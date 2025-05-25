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
        self.initialize_weights()

    def initialize_weights(self):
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

    def persist_weights(self):
        with open("agent_model.txt", 'w') as file:
            file.write(str(dict(self.card_selection_weights)) + "\n")
            file.write(str(dict(self.chip_removal_weights)) + "\n")
            file.write(str(dict(self.chip_placement_weights)) + "\n")

    def SelectAction(self, actions, game_state):
        self.initialize_weights()
        start_time = time.time()
        max_time = 0.9
        combined_state = (game_state, actions)
        if random.random() < EXPLORE_RATE:
            selected_action = random.choice(actions)
        else:
            selected_action = self.determine_best_action(combined_state, start_time, max_time)
        self.previous_state = combined_state
        self.previous_action = selected_action
        return selected_action

    def determine_best_action(self, combined_state, start_time=None, max_time=0.9, top_n=9):
        game_state, actions = combined_state
        if not actions:
            return None
        q_list = []
        for idx, action in enumerate(actions):
            features = self.extract_action_features(combined_state, action)
            q_value = self.calculate_q_value(action['type'], features)
            q_list.append((q_value, action))
            if start_time and (idx % 10 == 0) and (time.time() - start_time > max_time):
                break
        top_actions = sorted(q_list, key=lambda x: -x[0])[:top_n]
        best_action, best_q = top_actions[0][1], top_actions[0][0]
        for idx, (q_value, action) in enumerate(top_actions):
            if start_time and (idx % 10 == 0) and (time.time() - start_time > max_time):
                break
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
        for idx, (q_value, action) in enumerate(top_actions):
            if start_time and (idx % 10 == 0) and (time.time() - start_time > max_time):
                break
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
        
        # HOTB removal with dynamic urgency based on game state
        if position in [(4, 4), (4, 5), (5, 4), (5, 5)]:
            hotb_urgency = self.calculate_hotb_urgency(board)
            features['strategic_removal'] = hotb_urgency
            
            # Critical HOTB defense when opponent controls 2+ center positions
            my_color = game_state.agents[self.id].colour
            my_center, opp_center = self.count_hotb_control(board, my_color, opponent_color)
            
            if opp_center >= 2:  # Opponent threatening HOTB win
                features['prevent_hotb'] = 5.0  # Maximum priority
            elif opp_center >= 1 and my_center == 0:  # Opponent getting advantage
                features['prevent_hotb'] = 3.0  # High priority
        
        # Disruption detection for breaking opponent sequences
        if board[position[0]][position[1]] == opponent_color:
            features['disrupt_opponent'] = 1.0
            threat_level = self.assess_threat_level(position, board, opponent_color)
            features['threat_neutralization'] = threat_level
        
        return features

    def extract_placement_features(self, position, game_state):
        features = WeightVector()
        board = game_state.board.chips
        player_color = game_state.agents[self.id].colour
        opponent_color = game_state.agents[self.opponent_id].colour
        
        # HOTB placement with dynamic priority based on game state
        if position in [(4, 4), (4, 5), (5, 4), (5, 5)]:
            hotb_urgency = self.calculate_hotb_urgency(board)
            features['strategic_placement'] = hotb_urgency
            
            # Immediate win check - if we can win by controlling HOTB
            my_center, opp_center = self.count_hotb_control(board, player_color, opponent_color)
            if my_center == 3 and opp_center == 0:  # We can win immediately
                features['hotb_win'] = 10.0  # Absolute maximum priority
        
        # Evaluate sequence building potential
        x, y = position
        if board[x][y] == EMPTY:
            # Calculate connection strength in all four directions
            connection_strength = self.calculate_connection_strength(position, board, player_color)
            features['connection_potential'] = connection_strength
            
            # Defensive value for blocking opponent sequences
            defensive_value = self.calculate_defensive_value(position, board, opponent_color)
            features['defensive_value'] = defensive_value
            
            # Count adjacent friendly chips for clustering strategy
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
        """Evaluate the threat level of opponent chips at this position"""
        x, y = position
        max_threat = 0
        
        # Check consecutive opponent chips in four directions
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
        for dx, dy in directions:
            count = 0
            # Count in positive direction
            for i in range(1, 5):
                nx, ny = x + dx*i, y + dy*i
                if 0 <= nx < 10 and 0 <= ny < 10 and board[nx][ny] == opponent_color:
                    count += 1
                else:
                    break
            # Count in negative direction
            for i in range(1, 5):
                nx, ny = x - dx*i, y - dy*i
                if 0 <= nx < 10 and 0 <= ny < 10 and board[nx][ny] == opponent_color:
                    count += 1
                else:
                    break
            max_threat = max(max_threat, count)
        
        return min(max_threat / 4.0, 1.0)  # Normalize threat level to [0,1]

    def calculate_connection_strength(self, position, board, player_color):
        """Calculate the connection strength for sequence building at this position"""
        x, y = position
        total_strength = 0
        
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
        for dx, dy in directions:
            line_strength = 0
            # Check sequence potential in this direction
            for i in range(-4, 5):
                if i == 0: continue
                nx, ny = x + dx*i, y + dy*i
                if 0 <= nx < 10 and 0 <= ny < 10:
                    if board[nx][ny] == player_color:
                        line_strength += 1
            total_strength += line_strength
        
        return min(total_strength / 16.0, 1.0)  # Normalize to [0,1]

    def calculate_defensive_value(self, position, board, opponent_color):
        """Calculate the defensive value of placing a chip at this position"""
        x, y = position
        defensive_score = 0
        
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
        for dx, dy in directions:
            opp_count = 0
            # Count opponent chips in this direction
            for i in range(-4, 5):
                if i == 0: continue
                nx, ny = x + dx*i, y + dy*i
                if 0 <= nx < 10 and 0 <= ny < 10:
                    if board[nx][ny] == opponent_color:
                        opp_count += 1
            
            # Higher defensive value if opponent has many chips in this direction
            if opp_count >= 3:
                defensive_score += 2.0
            elif opp_count >= 2:
                defensive_score += 1.0
        
        return min(defensive_score, 2.0)  # Cap maximum defensive value

    def calculate_hotb_urgency(self, board):
        """Calculate dynamic HOTB urgency based on current board state"""
        player_color = game_state.agents[self.id].colour if hasattr(self, 'id') else None
        opponent_color = game_state.agents[self.opponent_id].colour if hasattr(self, 'opponent_id') else None
        
        # Use a simpler approach if we can't access game state
        if not player_color or not opponent_color:
            return 3.0  # Default high priority for HOTB
        
        my_center, opp_center = self.count_hotb_control(board, player_color, opponent_color)
        
        # Dynamic weight calculation based on HOTB control situation
        if my_center == 3 and opp_center == 0:
            return 10.0  # We can win immediately
        elif opp_center >= 2:
            return 8.0   # Opponent threatening win
        elif opp_center == 1 and my_center == 0:
            return 5.0   # Opponent getting advantage
        elif my_center >= 2:
            return 6.0   # We're close to winning
        elif my_center == 1 and opp_center == 0:
            return 4.0   # We have slight advantage
        else:
            return 3.0   # Normal HOTB priority

    def count_hotb_control(self, board, my_color, opp_color):
        """Count how many HOTB positions each player controls"""
        hotb_positions = [(4, 4), (4, 5), (5, 4), (5, 5)]
        my_count = 0
        opp_count = 0
        
        for pos in hotb_positions:
            if board[pos[0]][pos[1]] == my_color:
                my_count += 1
            elif board[pos[0]][pos[1]] == opp_color:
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
            return float('inf')
        min_distance = float('inf')
        for friendly_pos in friendly_positions:
            distance = abs(position[0] - friendly_pos[0]) + abs(position[1] - friendly_pos[1])
            min_distance = min(min_distance, distance)
        return min_distance
