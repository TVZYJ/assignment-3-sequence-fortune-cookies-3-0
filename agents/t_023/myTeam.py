# test 2 
from template import Agent
import time
from Sequence.sequence_model import SequenceGameRule as GameRule
from Sequence.sequence_model import COORDS
from Sequence.sequence_utils import EMPTY

heart_coords = [(4, 4), (4, 5), (5, 4), (5, 5)]
corner_coords = [(0, 0), (0, 9), (9, 0), (9, 9)]
directions = [(1,0), (0,1), (1,1), (1,-1)]
js = ['jd', 'jc', 'jh', 'js']

class myAgent(Agent):
    def __init__(self, _id):
        super().__init__(_id)
        self.id = _id
        self.rule = GameRule(2)
        self.TIME_LIMIT = 0.95

        # Super tactical weight system - more aggressive weights
        self.super_tactical_weights = {
            'instant_victory': 2000000,        # Immediate victory - highest priority
            'prevent_loss': 1800000,           # Prevent loss - second highest priority
            'quadruple_threat': 200000,        # Four-way threat - lethal combo
            'triple_threat': 150000,           # Triple threat
            'double_threat': 80000,            # Double threat
            'block_quadruple_threat': 180000,  # Block opponent's four-way threat
            'block_triple_threat': 120000,     # Block opponent's triple threat
            'center_domination': 60000,        # Center control
            'sequence_extension': 40000,       # Sequence extension
            'strategic_positioning': 30000,    # Strategic positioning
            'opponent_disruption': 25000,      # Disrupt opponent
            'tempo_advantage': 15000,          # Tempo advantage
            'resource_optimization': 10000,    # Resource optimization
            'board_control': 20000,            # Board control
            'endgame_acceleration': 35000      # Endgame acceleration
        }

        self.enhanced_position_matrix = self._build_enhanced_position_matrix()

        self.strategy_mode = "ultra_aggressive"
        self.aggression_multiplier = 1.0

        # Game Status Tracking
        self.move_count = 0
        self.opponent_move_patterns = []
        self.critical_positions = set()
        self.controlled_zones = set()
        
        # Threat Analysis Cache
        self.threat_cache = {}
        self.position_cache = {}

    # Construct an enhanced position evaluation matrix
    def _build_enhanced_position_matrix(self):
        matrix = {}
        centers = heart_coords
        
        for r in range(10):
            for c in range(10):
                value = 2000  # Increase the base value
                
                # Heart of Board is of extremely high value
                if (r, c) in centers:
                    value += 10000  # Significantly enhance the Heart of Board value
                
                # The sub-central area
                if abs(r - 4.5) <= 2.5 and abs(c - 4.5) <= 2.5 and (r, c) not in centers:
                    value += 5000
                
                # Diagonal lines and critical routes
                if r == c or r + c == 9:
                    value += 3000
                
                # Strategic key points
                strategic_points = [(2,2), (2,7), (7,2), (7,7), (1,4), (1,5), (8,4), (8,5), (4,1), (5,1), (4,8), (5,8)]
                if (r, c) in strategic_points:
                    value += 2000
                
                # Nonlinear attenuation from the center
                center_dist = min(abs(r - 4.5) + abs(c - 4.5), 10)
                value += max(0, 2000 - center_dist * center_dist * 50)
                
                # Marginal severe punishment
                if r in [0, 9] or c in [0, 9]:
                    value -= 1500
                
                # Extreme punishment in the corner
                if (r, c) in [(0,0), (0,9), (9,0), (9,9)]:
                    value -= 3000
                
                matrix[(r, c)] = max(value, 200)
        
        return matrix
    
    # how to select actions 
    def SelectAction(self, actions, game_state):
        self.move_count += 1
        turn_start = time.time()
        
        # Dynamic strategy adjustment
        self._update_super_tactical_analysis(game_state)
        
        # Decision Tree
        decision = self._execute_super_tactical_decision_tree(actions, game_state)
        
        return decision
    
    # update strategy analysis 
    def _update_super_tactical_analysis(self, game_state):
        board = game_state.board.chips
        total_pieces = sum(1 for row in board for cell in row if cell != EMPTY)
        
        # Dynamic game stages and offensive adjustments
        if total_pieces < 10:
            self.strategy_mode = "ultra_aggressive_opening"
            self.aggression_multiplier = 1.5
        elif total_pieces < 30:
            self.strategy_mode = "dominant_middle"
            self.aggression_multiplier = 1.8
        else:
            self.strategy_mode = "crushing_endgame"
            self.aggression_multiplier = 2.0

         # 增强威胁分析
        self._analyze_super_threat_landscape(game_state)
        
        # 识别关键控制区域
        self._identify_control_zones(game_state)

    # Analyze the super threat situation
    def _analyze_super_threat_landscape(self, game_state):
        board = game_state.board.chips
        my_colour = game_state.agents[self.id].colour
        opp_colour = game_state.agents[1-self.id].colour
        
        # Create an enhanced threat map
        self.my_super_threat_map = self._create_super_threat_map(board, my_colour)
        self.opp_super_threat_map = self._create_super_threat_map(board, opp_colour)
        
        # Identify super threat locations
        self.my_super_threats = [(pos, level) for pos, level in self.my_super_threat_map.items() if level >= 8]
        self.opp_super_threats = [(pos, level) for pos, level in self.opp_super_threat_map.items() if level >= 8]

    # Create a super threat map
    def _create_super_threat_map(self, board, colour):
        threat_map = {}
        
        for r in range(10):
            for c in range(10):
                if board[r][c] == EMPTY:
                    threat_level = self._calculate_super_threat_level(board, r, c, colour)
                    if threat_level > 0:
                        threat_map[(r, c)] = threat_level
        
        return threat_map
    
    # Calculate the super threat level
    def _calculate_super_threat_level(self, board, r, c, colour):
        board[r][c] = colour
        
        max_threat = 0
        threat_directions = []
        total_threat_value = 0
        
        for dr, dc in directions:
            line_length = self._count_line_length(board, r, c, dr, dc, colour)
            
            if line_length >= 5:
                max_threat = 15  # win immediately
                break
            elif line_length >= 4:
                max_threat = max(max_threat, 12)
                threat_directions.append((dr, dc, 4))
                total_threat_value += 12
            elif line_length >= 3:
                max_threat = max(max_threat, 8)
                threat_directions.append((dr, dc, 3))
                total_threat_value += 8
            elif line_length >= 2:
                max_threat = max(max_threat, 3)
                threat_directions.append((dr, dc, 2))
                total_threat_value += 3
        
        # Multi-directional threat super reward
        if len(threat_directions) >= 4:
            max_threat += 20  # Four-direction threat
        elif len(threat_directions) >= 3:
            max_threat += 15  # Three-direction threat
        elif len(threat_directions) >= 2:
            max_threat += 10  # Two-direction threat
        
        # Super rewards for strong threat combinations
        strong_threats = [t for t in threat_directions if t[2] >= 4]
        if len(strong_threats) >= 2:
            max_threat += 25  # Multiple strong threats
        
        board[r][c] = EMPTY
        return max_threat
    
    # Identify the control area
    def _identify_control_zones(self, game_state):
        board = game_state.board.chips
        my_colour = game_state.agents[self.id].colour
        
        # Reset the control area
        self.controlled_zones.clear()
        
        # Central Control Area
        centers = heart_coords
        my_center_control = sum(1 for r, c in centers if board[r][c] == my_colour)
        if my_center_control >= 2:
            self.controlled_zones.add("center")
        
        # Diagonal control
        main_diag_control = sum(1 for i in range(10) if board[i][i] == my_colour)
        anti_diag_control = sum(1 for i in range(10) if board[i][9-i] == my_colour)
        
        if main_diag_control >= 4:
            self.controlled_zones.add("main_diagonal")
        if anti_diag_control >= 4:
            self.controlled_zones.add("anti_diagonal")

    # execute decision tree
    def _execute_super_tactical_decision_tree(self, actions, game_state):
        # 1. Immediate Win Check - Highest priority
        victory_move = self._find_super_victory_move(actions, game_state)
        if victory_move:
            return victory_move
        
        # 2. Prevent immediate failure - secondary high priority
        critical_defense = self._find_super_critical_defense(actions, game_state)
        if critical_defense:
            return critical_defense
        
        # 3. Create super multiple threats
        super_multi_threat = self._create_super_multiple_threats(actions, game_state)
        if super_multi_threat:
            return super_multi_threat
        
        # 4. Block the opponent's super threat
        block_super_threat = self._block_super_threats(actions, game_state)
        if block_super_threat:
            return block_super_threat
        
        # 5. Central Dominance Tactics
        center_domination = self._execute_center_domination(actions, game_state)
        if center_domination:
            return center_domination
        
        # 6. Optimize dead cards and resources
        resource_optimization = self._optimize_super_resources(actions, game_state)
        if resource_optimization:
            return resource_optimization
        
        # 7. Ultimate Tactical Choice
        return self._select_ultimate_tactical_move(actions, game_state)
    
    # Search for the super winning move
    def _find_super_victory_move(self, actions, game_state):
        for action in actions:
            if action.get('type') == 'place':
                if self._is_super_victory_move(action, game_state):
                    return action
        return None
    
    # Check if it is a super winning move
    def _is_super_victory_move(self, action, game_state):
        if action.get('type') != 'place':
            return False
        
        r, c = action.get('coords', (None, None))
        if r is None:
            return False
        
        ## Simulation Place
        board_copy = [row.copy() for row in game_state.board.chips]
        board_copy[r][c] = game_state.agents[self.id].colour
        
        # Check the sequence to win
        seq_info, _ = self.rule.checkSeq(board_copy, 
                                        game_state.agents[self.id], 
                                        (r, c))
        
        # The inspection center won
        centers = heart_coords
        center_win = all(board_copy[x][y] == game_state.agents[self.id].colour for x, y in centers)
        
        return (seq_info and seq_info.get('num_seq', 0) > 0) or center_win
    
    # Search for Super Critical Defenses
    def _find_super_critical_defense(self, actions, game_state):
        opp_colour = game_state.agents[1-self.id].colour
        board = game_state.board.chips
        
        # Find the super threat of the opponent
        super_critical_threats = [pos for pos, level in self.opp_super_threats if level >= 12]
        
        if not super_critical_threats:
            return None
        
        # Search for defensive actions
        for action in actions:
            if action.get('type') == 'place':
                r, c = action['coords']
                if (r, c) in super_critical_threats:
                    return action
            elif action.get('type') == 'remove':
                r, c = action['coords']
                if self._is_super_critical_removal(board, r, c, opp_colour):
                    return action
        
        return None
    
    # Create Super Multiple Threats
    def _create_super_multiple_threats(self, actions, game_state):
        board = game_state.board.chips
        my_colour = game_state.agents[self.id].colour
        
        best_super_threat = None
        best_threat_score = 0
        
        for action in actions:
            if action.get('type') == 'place':
                r, c = action['coords']
                threat_score = self._calculate_super_threat_score(board, r, c, my_colour)
                
                if threat_score > best_threat_score:
                    best_threat_score = threat_score
                    best_super_threat = action
        
        # Higher threshold requirements
        if best_threat_score >= 8:
            return best_super_threat
        
        return None
    
    # Calculate the super threat score
    def _calculate_super_threat_score(self, board, r, c, colour):
        board[r][c] = colour
        
        threat_score = 0
        strong_threats = 0
        medium_threats = 0
        threat_directions = []
        
        for dr, dc in directions:
            line_length = self._count_line_length(board, r, c, dr, dc, colour)
            
            if line_length >= 4:
                strong_threats += 1
                threat_score += 8
                threat_directions.append((dr, dc, 4))
            elif line_length >= 3:
                medium_threats += 1
                threat_score += 3
                threat_directions.append((dr, dc, 3))
            elif line_length >= 2:
                threat_score += 1
                threat_directions.append((dr, dc, 2))
        
        # Super Threat Combo Rewards
        if strong_threats >= 3:
            threat_score += 30  # Three strong threats
        elif strong_threats >= 2:
            threat_score += 20  # Two strong threats
        elif strong_threats >= 1 and medium_threats >= 2:
            threat_score += 15  # One strong and two neutral threats
        elif len(threat_directions) >= 3:
            threat_score += 10  # Three-directional threat
        
        board[r][c] = EMPTY
        return threat_score
    
    # Stop the super threat
    def _block_super_threats(self, actions, game_state):
        opp_colour = game_state.agents[1-self.id].colour
        board = game_state.board.chips
        
        # Locate the dangerous position of the opponent
        dangerous_positions = []
        
        for r in range(10):
            for c in range(10):
                if board[r][c] == EMPTY:
                    threat_score = self._calculate_super_threat_score(board, r, c, opp_colour)
                    if threat_score >= 5:
                        dangerous_positions.append((r, c, threat_score))
        
        # Sort by threat level
        dangerous_positions.sort(key=lambda x: x[2], reverse=True)
        
        # Search for blocking actions
        for action in actions:
            if action.get('type') == 'place':
                r, c = action['coords']
                for pos_r, pos_c, _ in dangerous_positions[:3]: # Only consider the first three most dangerous ones
                    if (r, c) == (pos_r, pos_c):
                        return action
        
        return None
    
    # Executive center rule
    def _execute_center_domination(self, actions, game_state):
        board = game_state.board.chips
        centers = heart_coords
        my_colour = game_state.agents[self.id].colour
        opp_colour = game_state.agents[1-self.id].colour
        
        # Computing center control status
        my_centers = sum(1 for r, c in centers if board[r][c] == my_colour)
        opp_centers = sum(1 for r, c in centers if board[r][c] == opp_colour)
        empty_centers = [(r, c) for r, c in centers if board[r][c] == EMPTY]
        
        # If we are leading or tied, keep occupying the center
        if my_centers >= opp_centers and empty_centers:
            for action in actions:
                if action.get('type') == 'place':
                    r, c = action['coords']
                    if (r, c) in empty_centers:
                        return action
        
        return None
    
    # Optimize super resources
    def _optimize_super_resources(self, actions, game_state):
        board = game_state.board.chips
        
        for action in actions:
            if action.get('type') == 'trade':
                play_card = action.get('play_card')
                draft_card = action.get('draft_card')
                
                if self._is_dead_card(play_card, board):
                    # Get Jack first
                    if draft_card in js:
                        return action
                    # Or get a super high-value card
                    elif self._calculate_super_card_value(draft_card, board) > 2000:
                        return action
        
        return None
    
    # Choose the ultimate move
    def _select_ultimate_tactical_move(self, actions, game_state):
        best_action = None
        best_score = float('-inf')
        
        for action in actions:
            score = self._evaluate_super_tactical_action(action, game_state)
            
            if score > best_score:
                best_score = score
                best_action = action
        
        return best_action
    
    # Check if it is a dead card
    def _is_dead_card(self, card, board):
        if card in js:
            return False
        
        positions = COORDS.get(card, [])
        return all(board[r][c] != EMPTY for r, c in positions)
    
    # evaluate moves
    def _evaluate_super_tactical_action(self, action, game_state):
        board = game_state.board.chips
        my_colour = game_state.agents[self.id].colour
        opp_colour = game_state.agents[1-self.id].colour
        
        score = 0
        action_type = action.get('type')
        
        # —————————————————————————————————————————Place——————————————————————————————————————————— #
        if action_type == 'place':
            r, c = action['coords']
            
            # Enhanced base location value
            base_value = self.enhanced_position_matrix.get((r, c), 0)
            score += base_value * self.aggression_multiplier
            
            # Super Threats Create Value
            threat_score = self._calculate_super_threat_score(board, r, c, my_colour)
            score += threat_score * self.super_tactical_weights['sequence_extension']
            
            # Multiple Threat Super Rewards
            if threat_score >= 8:
                score += self.super_tactical_weights['quadruple_threat']
            elif threat_score >= 5:
                score += self.super_tactical_weights['triple_threat']
            elif threat_score >= 3:
                score += self.super_tactical_weights['double_threat']
            
            # Stop the opponent from threatening
            opp_threat_blocked = self.opp_super_threat_map.get((r, c), 0)
            if opp_threat_blocked >= 12:
                score += self.super_tactical_weights['block_quadruple_threat']
            elif opp_threat_blocked >= 8:
                score += self.super_tactical_weights['block_triple_threat']
            else:
                score += opp_threat_blocked * self.super_tactical_weights['opponent_disruption']
            
            # Central Control Super Rewards
            centers = heart_coords
            if (r, c) in centers:
                score += self.super_tactical_weights['center_domination'] * self.aggression_multiplier
            
            # game board Control rewards
            if "center" in self.controlled_zones:
                score += self.super_tactical_weights['board_control']
            
            # endgame accelerate
            if self.strategy_mode == "crushing_endgame":
                score += self.super_tactical_weights['endgame_acceleration']
            
        # —————————————————————————————————————————Remove——————————————————————————————————————————— #
        elif action_type == 'remove':
            r, c = action['coords']
            
            # Super Destructive Value
            if self._is_super_critical_removal(board, r, c, opp_colour):
                score += self.super_tactical_weights['opponent_disruption'] * 2
        
        # —————————————————————————————————————————Trade——————————————————————————————————————————— #
        elif action_type == 'trade':
            # Super Transaction Value
            trade_value = self._calculate_super_trade_value(action, game_state)
            score += trade_value
        
        return score

    # Calculate the value of the Super Card
    def _calculate_super_card_value(self, card, board):
            if card in js:
                return 5000
            
            positions = COORDS.get(card, [])
            total_value = 0
            
            for r, c in positions:
                if board[r][c] == EMPTY:
                    # Enhanced location value
                    total_value += self.enhanced_position_matrix.get((r, c), 0)
                    
                    # Threat Potential Value
                    threat_potential = self.my_super_threat_map.get((r, c), 0)
                    total_value += threat_potential * 500
            
            return total_value
    
    # Check whether it is a super critical remove 
    def _is_super_critical_removal(self, board, r, c, opp_colour):
        if board[r][c] != opp_colour:
            return False
        
        # Check the impact after remove
        original = board[r][c]
        board[r][c] = EMPTY
        
        impact = 0
        for dr, dc in directions:
            line_impact = self._calculate_line_disruption_impact(board, r, c, dr, dc, opp_colour)
            impact += line_impact
        
        board[r][c] = original
        return impact >= 5  # more threshold
    
    # Calculate the impact of connection failure
    def _calculate_line_disruption_impact(self, board, r, c, dr, dc, colour):
        forward = 0
        for i in range(1, 5):
            nr, nc = r + dr * i, c + dc * i
            if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == colour:
                forward += 1
            else:
                break
        
        backward = 0
        for i in range(1, 5):
            nr, nc = r - dr * i, c - dc * i
            if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == colour:
                backward += 1
            else:
                break
        
        total_length = forward + backward
        return total_length if total_length >= 2 else 0
    
    # Calculate the supertransaction value
    def _calculate_super_trade_value(self, action, game_state):
        play_card = action.get('play_card')
        draft_card = action.get('draft_card')
        board = game_state.board.chips
        
        if self._is_dead_card(play_card, board):
            return 5000  # Trade dead cards with extremely high value
        
        draft_value = self._calculate_super_card_value(draft_card, board)
        play_value = self._calculate_super_card_value(play_card, board)
        
        return draft_value - play_value

    # Calculate the length of the connecting lines
    def _count_line_length(self, board, r, c, dr, dc, colour):
        count = 1  # include this position
        
        # towards
        for i in range(1, 5):
            nr, nc = r + dr * i, c + dc * i
            if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == colour:
                count += 1
            else:
                break
        
        # backwards 
        for i in range(1, 5):
            nr, nc = r - dr * i, c - dc * i
            if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == colour:
                count += 1
            else:
                break
        
        return count 