from template import Agent
import time
import random
import pickle
import os
from Sequence.sequence_model import SequenceGameRule as GameRule
from Sequence.sequence_model import COORDS
from Sequence.sequence_utils import EMPTY
from collections import defaultdict

class myAgent(Agent):
    def __init__(self, _id):
        super().__init__(_id)
        self.id = _id
        self.rule = GameRule(2)
        self.TIME_LIMIT = 0.95  # Time limit (in seconds) for action selection
        
        # Q-Learning hyperparameters
        self.learning_rate = 0.1
        self.discount_factor = 0.95
        self.epsilon = 0.1  # Exploration rate
        self.epsilon_decay = 0.995
        self.min_epsilon = 0.01
        
        # Q-table and visitation counts
        self.q_table = defaultdict(lambda: defaultdict(float))
        self.state_action_counts = defaultdict(lambda: defaultdict(int))
        self.last_state = None
        self.last_action = None
        self.last_reward = 0
        
        # Feature weights (for heuristic scoring, may be updated by learning)
        self.feature_weights = {
            'sequence_potential': 100,
            'center_control': 80,
            'threat_creation': 90,
            'threat_blocking': 95,
            'position_value': 60,
            'card_efficiency': 70,
            'opponent_disruption': 85
        }
        
        # Model persistence
        self.model_file = "qlearning_model.pkl"
        self.load_model()
        
    def load_model(self):
        """Load the trained model from disk, if it exists."""
        if os.path.exists(self.model_file):
            try:
                with open(self.model_file, 'rb') as f:
                    data = pickle.load(f)
                    self.q_table = data.get('q_table', defaultdict(lambda: defaultdict(float)))
                    self.feature_weights = data.get('weights', self.feature_weights)
                    self.epsilon = data.get('epsilon', self.epsilon)
                print(f"Loaded Q-Learning model, Q-table size: {len(self.q_table)}")
            except:
                print("Failed to load model, using default parameters.")
    
    def save_model(self):
        """Save the trained model to disk."""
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
        """
        Main function to select an action:
        1. Check for an immediate win.
        2. Check for critical threats that must be blocked.
        3. Use a fast heuristic to select the best action.
        """
        turn_start = time.time()
        
        # 1. Check for immediate win
        for action in actions:
            if self.is_winning_move_fast(game_state, action):
                return action
        
        # 2. Check for critical block
        critical_block = self.find_critical_blocks_fast(game_state, actions)
        if critical_block:
            return critical_block
        
        # 3. Fast heuristic selection
        return self.select_action_fast(actions, game_state, turn_start)
    
    def is_winning_move_fast(self, game_state, action):
        """
        Quickly check if this move results in an immediate win (center control).
        """
        if action.get('type') != 'place':
            return False
            
        r, c = action.get('coords', (None, None))
        if r is None:
            return False
        
        # Check for center win
        centers = [(4,4), (4,5), (5,4), (5,5)]
        if (r, c) in centers:
            board = game_state.board.chips
            my_colour = game_state.agents[self.id].colour
            my_centers = sum(1 for x, y in centers if board[x][y] == my_colour)
            if my_centers >= 3:
                return True
        
        return False
    
    def find_critical_blocks_fast(self, game_state, actions):
        """
        Quickly identify critical blocks to prevent an opponent's win.
        Returns the action that blocks the opponent, or None if not needed.
        """
        opp_colour = game_state.agents[1-self.id].colour
        board = game_state.board.chips
        
        # Check for center block
        centers = [(4,4), (4,5), (5,4), (5,5)]
        opp_centers = sum(1 for r, c in centers if board[r][c] == opp_colour)
        
        if opp_centers >= 3:
            for action in actions:
                if action.get('type') == 'place':
                    r, c = action['coords']
                    if (r, c) in centers and board[r][c] == EMPTY:
                        return action
        
        return None
    
    def select_action_fast(self, actions, game_state, turn_start):
        """
        Quickly select an action using a simple heuristic.
        Returns the best action by score, or the first action if time runs out.
        """
        best_action = None
        best_score = float('-inf')
        
        for action in actions:
            if time.time() - turn_start > 0.8:  # Leave a safety margin for time
                break
                
            score = self.evaluate_action_simple(action, game_state)
            if score > best_score:
                best_score = score
                best_action = action
        
        return best_action if best_action else actions[0]
    
    def evaluate_action_simple(self, action, game_state):
        """
        Simple heuristic evaluation for an action.
        Returns a score based on center control, position value, adjacency, and Jack trades.
        """
        score = 0
        board = game_state.board.chips
        my_colour = game_state.agents[self.id].colour
        
        if action.get('type') == 'place':
            r, c = action['coords']
            
            # Center control
            centers = [(4,4), (4,5), (5,4), (5,5)]
            if (r, c) in centers:
                score += 1000
            
            # Position value
            center_dist = abs(r - 4.5) + abs(c - 4.5)
            score += max(0, 50 - center_dist * 5)
            
            # Simple adjacency check
            for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
                count = 1
                # Forward
                nr, nc = r + dr, c + dc
                if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == my_colour:
                    count += 1
                # Backward
                nr, nc = r - dr, c - dc
                if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == my_colour:
                    count += 1
                
                if count >= 3:
                    score += 200
                elif count >= 2:
                    score += 50
                    
        elif action.get('type') == 'trade':
            draft_card = action.get('draft_card')
            if draft_card in ['jd', 'jc', 'jh', 'js']:
                score += 100
        
        return score
    
    def update_q_value(self, state, action, reward, next_state):
        """
        Update Q-value using standard Q-learning update rule.
        """
        current_q = self.q_table[state][action]
        
        # Find the max Q-value for the next state
        max_next_q = 0
        if next_state in self.q_table:
            max_next_q = max(self.q_table[next_state].values()) if self.q_table[next_state] else 0
        
        # Q-learning update formula
        new_q = current_q + self.learning_rate * (reward + self.discount_factor * max_next_q - current_q)
        self.q_table[state][action] = new_q
        
        # Update visitation counts
        self.state_action_counts[state][action] += 1
        
        # Decay epsilon for exploration
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)
    
    def get_state_features(self, game_state):
        """
        Extract state features for Q-learning.
        Returns a tuple representing the state feature vector.
        """
        board = game_state.board.chips
        my_colour = game_state.agents[self.id].colour
        opp_colour = game_state.agents[1-self.id].colour
        
        features = []
        
        # 1. Sequence completion difference
        my_seqs = game_state.agents[self.id].completed_seqs
        opp_seqs = game_state.agents[1-self.id].completed_seqs
        features.append(my_seqs - opp_seqs)
        
        # 2. Center control
        centers = [(4,4), (4,5), (5,4), (5,5)]
        my_centers = sum(1 for r, c in centers if board[r][c] == my_colour)
        opp_centers = sum(1 for r, c in centers if board[r][c] == opp_colour)
        features.append(my_centers - opp_centers)
        
        # 3. Threats
        my_threats = self.count_threats(board, my_colour)
        opp_threats = self.count_threats(board, opp_colour)
        features.append(my_threats - opp_threats)
        
        # 4. Board control
        my_chips = sum(1 for row in board for cell in row if cell == my_colour)
        opp_chips = sum(1 for row in board for cell in row if cell == opp_colour)
        features.append(my_chips - opp_chips)
        
        # 5. Potential sequences
        my_potential = self.count_potential_sequences(board, my_colour)
        opp_potential = self.count_potential_sequences(board, opp_colour)
        features.append(my_potential - opp_potential)
        
        # 6. Game phase
        total_chips = my_chips + opp_chips
        if total_chips < 20:
            phase = 0  # Opening
        elif total_chips < 60:
            phase = 1  # Midgame
        else:
            phase = 2  # Endgame
        features.append(phase)
        
        # 7. Hand quality (simplified)
        hand_quality = self.evaluate_hand_quality(game_state)
        features.append(hand_quality)
        
        return tuple(features)
    
    def calculate_reward(self, game_state):
        """
        Calculate the reward for the current game state.
        Reward includes sequences, center control, threats, and position control.
        """
        my_agent = game_state.agents[self.id]
        opp_agent = game_state.agents[1-self.id]
        
        reward = 0
        
        # Sequence reward
        seq_diff = my_agent.completed_seqs - opp_agent.completed_seqs
        reward += seq_diff * 1000
        
        # Center control reward
        board = game_state.board.chips
        centers = [(4,4), (4,5), (5,4), (5,5)]
        my_centers = sum(1 for r, c in centers if board[r][c] == my_agent.colour)
        if my_centers == 4:
            reward += 2000  # Center win
        elif my_centers >= 3:
            reward += 500
        elif my_centers >= 2:
            reward += 200
        
        # Threat creation reward
        my_threats = self.count_threats(board, my_agent.colour)
        reward += my_threats * 100
        
        # Blocking opponent threats reward (negative)
        opp_threats = self.count_threats(board, opp_agent.colour)
        reward -= opp_threats * 150
        
        # Position control reward
        my_chips = sum(1 for row in board for cell in row if cell == my_agent.colour)
        opp_chips = sum(1 for row in board for cell in row if cell == opp_agent.colour)
        reward += (my_chips - opp_chips) * 10
        
        return reward
    
    def is_winning_move(self, game_state, action):
        """
        Check whether this move leads to a win (sequence or center).
        """
        if action.get('type') != 'place':
            return False
            
        r, c = action.get('coords', (None, None))
        if r is None:
            return False
            
        # Simulate the placement
        board_copy = [row.copy() for row in game_state.board.chips]
        board_copy[r][c] = game_state.agents[self.id].colour
        
        # Check for sequence win
        seq_info, _ = self.rule.checkSeq(board_copy, 
                                        game_state.agents[self.id], 
                                        (r, c))
        
        # Check for center win
        centers = [(4,4), (4,5), (5,4), (5,5)]
        center_win = all(board_copy[x][y] == game_state.agents[self.id].colour for x, y in centers)
        
        return (seq_info and seq_info.get('num_seq', 0) > 0) or center_win
    
    def find_critical_blocks(self, game_state, actions):
        """
        Identify actions that block critical opponent threats.
        """
        opp_colour = game_state.agents[1-self.id].colour
        board = game_state.board.chips
        
        # Check for immediate opponent win threats
        for action in actions:
            if action.get('type') == 'place':
                r, c = action['coords']
                if self.blocks_immediate_win(board, r, c, opp_colour):
                    return action
            elif action.get('type') == 'remove':
                r, c = action['coords']
                if self.is_critical_removal(board, r, c, opp_colour):
                    return action
        
        return None
    
    def blocks_immediate_win(self, board, r, c, opp_colour):
        """
        Check whether this move blocks the opponent's immediate win.
        """
        # Simulate opponent placement at (r, c)
        board_copy = [row.copy() for row in board]
        board_copy[r][c] = opp_colour
        
        # Check for 5-in-a-row
        for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
            if self.count_line_length(board_copy, r, c, dr, dc, opp_colour) >= 5:
                return True
        
        # Check for center win
        centers = [(4,4), (4,5), (5,4), (5,5)]
        if (r, c) in centers:
            opp_centers = sum(1 for x, y in centers if board[x][y] == opp_colour)
            if opp_centers >= 3:
                return True
        
        return False
    
    def is_critical_removal(self, board, r, c, opp_colour):
        """
        Check if removing at (r, c) breaks an opponent's 4-in-a-row.
        """
        if board[r][c] != opp_colour:
            return False
        
        # Check if removal disrupts a 4-in-a-row
        for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
            if self.count_line_length(board, r, c, dr, dc, opp_colour) >= 4:
                return True
        
        return False
    
    def count_line_length(self, board, r, c, dr, dc, colour):
        """
        Count the length of contiguous chips in both directions from (r, c).
        """
        count = 1
        
        # Forward direction
        for i in range(1, 5):
            nr, nc = r + dr*i, c + dc*i
            if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == colour:
                count += 1
            else:
                break
        
        # Backward direction
        for i in range(1, 5):
            nr, nc = r - dr*i, c - dc*i
            if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == colour:
                count += 1
            else:
                break
        
        return count
    
    def count_threats(self, board, colour):
        """
        Count the number of threats (4-in-a-row with one empty spot).
        """
        threats = 0
        
        for r in range(10):
            for c in range(10):
                if board[r][c] == EMPTY:
                    # Check if placing here creates a 4-in-a-row
                    board[r][c] = colour
                    for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
                        if self.count_line_length(board, r, c, dr, dc, colour) >= 4:
                            threats += 1
                    board[r][c] = EMPTY
        
        return threats
    
    def count_potential_sequences(self, board, colour):
        """
        Count the number of potential sequences on the board.
        """
        potential = 0
        
        for r in range(10):
            for c in range(10):
                if board[r][c] == EMPTY:
                    for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
                        # Examine 5-cell windows for sequence potential
                        for offset in range(-4, 1):
                            window = [(r + dr*(offset+i), c + dc*(offset+i)) for i in range(5)]
                            if all(0 <= x < 10 and 0 <= y < 10 for x, y in window):
                                values = [board[x][y] for x, y in window]
                                my_count = values.count(colour)
                                empty_count = values.count(EMPTY)
                                opp_count = len(values) - my_count - empty_count
                                
                                if my_count >= 2 and opp_count == 0 and empty_count <= 3:
                                    potential += 1
        
        return potential
    
    def evaluate_hand_quality(self, game_state):
        """
        Evaluate the quality of the current hand.
        Jacks are highly valued, and more open positions for other cards increase the value.
        """
        try:
            hand = game_state.agents[self.id].hand
            if not hand:
                return 0
            
            quality = 0
            board = game_state.board.chips
            
            for card in hand:
                if card in ['jd', 'jc', 'jh', 'js']:
                    quality += 10  # Jacks are highly valuable
                else:
                    positions = COORDS.get(card, [])
                    available_positions = sum(1 for r, c in positions if board[r][c] == EMPTY)
                    quality += available_positions
            
            return quality / len(hand) if hand else 0
        except:
            return 0
    
    def evaluate_action_heuristic(self, action, game_state):
        """
        Heuristic evaluation for an action using multiple features.
        """
        score = 0
        board = game_state.board.chips
        my_colour = game_state.agents[self.id].colour
        opp_colour = game_state.agents[1-self.id].colour
        
        if action.get('type') == 'place':
            r, c = action['coords']
            
            # Sequence potential
            potential = self.calculate_sequence_potential(r, c, board, my_colour)
            score += potential * self.feature_weights['sequence_potential']
            
            # Center control
            centers = [(4,4), (4,5), (5,4), (5,5)]
            if (r, c) in centers:
                score += self.feature_weights['center_control']
            
            # Threats created
            threats_created = self.calculate_threats_created(r, c, board, my_colour)
            score += threats_created * self.feature_weights['threat_creation']
            
            # Blocking opponent
            blocks_opponent = self.calculate_opponent_blocking(r, c, board, opp_colour)
            score += blocks_opponent * self.feature_weights['threat_blocking']
            
            # Position value
            position_value = self.calculate_position_value(r, c, board)
            score += position_value * self.feature_weights['position_value']
            
        elif action.get('type') == 'remove':
            r, c = action['coords']
            removal_value = self.calculate_removal_value(r, c, board, opp_colour)
            score += removal_value * self.feature_weights['opponent_disruption']
            
        elif action.get('type') == 'trade':
            trade_value = self.calculate_trade_value(action, game_state)
            score += trade_value * self.feature_weights['card_efficiency']
        
        return score
    
    def calculate_sequence_potential(self, r, c, board, colour):
        """
        Calculate sequence potential at position (r, c).
        """
        potential = 0
        
        for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
            for offset in range(-4, 1):
                count = 0
                empties = 0
                
                for i in range(5):
                    nr, nc = r + dr*(offset+i), c + dc*(offset+i)
                    if 0 <= nr < 10 and 0 <= nc < 10:
                        if board[nr][nc] == colour or (nr, nc) == (r, c):
                            count += 1
                        elif board[nr][nc] == EMPTY:
                            empties += 1
                        else:
                            break
                    else:
                        break
                
                if count >= 2 and empties <= 3:
                    potential += count
        
        return potential
    
    def calculate_threats_created(self, r, c, board, colour):
        """
        Calculate the number of threats created by placing at (r, c).
        """
        threats = 0
        
        # Simulate placement
        board[r][c] = colour
        
        for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
            if self.count_line_length(board, r, c, dr, dc, colour) >= 4:
                threats += 1
        
        # Restore
        board[r][c] = EMPTY
        
        return threats
    
    def calculate_opponent_blocking(self, r, c, board, opp_colour):
        """
        Calculate the value of blocking opponent threats at (r, c).
        """
        blocking_value = 0
        
        for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
            for offset in range(-4, 1):
                window = [(r + dr*(offset+i), c + dc*(offset+i)) for i in range(5)]
                if all(0 <= x < 10 and 0 <= y < 10 for x, y in window):
                    values = [board[x][y] for x, y in window]
                    opp_count = values.count(opp_colour)
                    empty_count = values.count(EMPTY)
                    
                    if opp_count >= 3 and empty_count <= 2 and (r, c) in window:
                        blocking_value += opp_count
        
        return blocking_value
    
    def calculate_position_value(self, r, c, board):
        """
        Calculate position value for a move at (r, c).
        Central positions and connections are more valuable.
        """
        center_distance = min(abs(r-4.5) + abs(c-4.5), 8)
        position_value = 8 - center_distance
        
        # Connection bonus
        connections = 0
        for dr, dc in [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] != EMPTY:
                connections += 1
        
        return position_value + connections
    
    def calculate_removal_value(self, r, c, board, opp_colour):
        """
        Calculate the value of removing a chip at (r, c).
        """
        if board[r][c] != opp_colour:
            return -100
        
        value = 0
        
        for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
            line_length = self.count_line_length(board, r, c, dr, dc, opp_colour)
            if line_length >= 3:
                value += line_length * 10
        
        return value
    
    def calculate_trade_value(self, action, game_state):
        """
        Calculate the value of a trade action.
        Jacks are valuable, and trading dead cards is also rewarded.
        """
        play_card = action.get('play_card')
        draft_card = action.get('draft_card')
        
        value = 0
        
        # Jack values
        jack_values = {'jd': 20, 'jc': 20, 'jh': 15, 'js': 15}
        
        if draft_card in jack_values:
            value += jack_values[draft_card]
        
        if play_card in jack_values:
            value -= jack_values[play_card]
        
        # Check if trading a dead card
        board = game_state.board.chips
        if play_card not in jack_values:
            positions = COORDS.get(play_card, [])
            if all(board[r][c] != EMPTY for r, c in positions):
                value += 10  # Trading dead card is good
        
        return value
    
    def get_action_key(self, action):
        """
        Get a unique identifier for an action for use in Q-table.
        """
        return (
            action.get('type'),
            action.get('play_card'),
            action.get('draft_card'),
            action.get('coords')
        )
    
    def __del__(self):
        """Destructor: save model automatically upon deletion."""
        try:
            self.save_model()
        except:
            pass
