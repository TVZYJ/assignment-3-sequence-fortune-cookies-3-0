# test 2

from template import Agent
import time
from Sequence.sequence_model import SequenceGameRule as GameRule
from Sequence.sequence_model import COORDS
from Sequence.sequence_utils import EMPTY

heart_coords = [(4, 4), (4, 5), (5, 4), (5, 5)]
from template import Agent
import time
from Sequence.sequence_model import SequenceGameRule as GameRule
from Sequence.sequence_model import COORDS
from Sequence.sequence_utils import EMPTY
import random

class myAgent(Agent):
    def __init__(self, _id):
        super().__init__(_id)
        self.id = _id
        self.rule = GameRule(2)
        self.TIME_LIMIT = 0.95
        
        self.weights = {
            'immediate_win': 10000,
            'block_opponent_win': 9000,
            'create_threat': 3000,
            'block_threat': 2500,
            'center_control': 2000,
            'sequence_potential': 1500,
            'position_value': 800,
            'card_efficiency': 600,
            'tempo_advantage': 400
        }
        
        self.game_phase = "opening"
        self.opponent_threats = []
        self.my_threats = []
        
    def SelectAction(self, actions, game_state):
        turn_start = time.time()
        
        for action in actions:
            if self._is_immediate_win_fast(game_state, action):
                return action
        
        block_action = self._block_opponent_win_fast(game_state, actions)
        if block_action:
            return block_action
        
        return self._fast_greedy_select(game_state, actions, turn_start)
    
    def _is_immediate_win_fast(self, game_state, action):
        if action.get('type') != 'place':
            return False
            
        r, c = action.get('coords', (None, None))
        if r is None:
            return False
        
        centers = [(4,4), (4,5), (5,4), (5,5)]
        if (r, c) in centers:
            board = game_state.board.chips
            my_colour = game_state.agents[self.id].colour
            my_centers = sum(1 for x, y in centers if board[x][y] == my_colour)
            if my_centers >= 3:
                return True
        
        return False
    
    def _block_opponent_win_fast(self, game_state, actions):
        opp_colour = game_state.agents[1-self.id].colour
        board = game_state.board.chips
        
        centers = [(4,4), (4,5), (5,4), (5,5)]
        opp_centers = sum(1 for r, c in centers if board[r][c] == opp_colour)
        
        if opp_centers >= 3:
            for action in actions:
                if action.get('type') == 'place':
                    r, c = action['coords']
                    if (r, c) in centers and board[r][c] == EMPTY:
                        return action
        
        return None
    
    def _fast_greedy_select(self, game_state, actions, turn_start):
        best_action = None
        best_score = float('-inf')
        
        for action in actions:
            if time.time() - turn_start > 0.8:  
                break
                
            score = self._quick_evaluate_action(game_state, action)
            if score > best_score:
                best_score = score
                best_action = action
        
        return best_action if best_action else actions[0]
    
    def _quick_evaluate_action(self, game_state, action):
        score = 0
        board = game_state.board.chips
        my_colour = game_state.agents[self.id].colour
        opp_colour = game_state.agents[1-self.id].colour
        
        if action.get('type') == 'place':
            r, c = action['coords']
            
            centers = [(4,4), (4,5), (5,4), (5,5)]
            if (r, c) in centers:
                score += 2000
            
            for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
                count = 1
                nr, nc = r + dr, c + dc
                while 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == my_colour:
                    count += 1
                    nr += dr
                    nc += dc
                nr, nc = r - dr, c - dc
                while 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == my_colour:
                    count += 1
                    nr -= dr
                    nc -= dc
                
                if count >= 4:
                    score += 1000
                elif count >= 3:
                    score += 500
                elif count >= 2:
                    score += 100
            
            center_dist = abs(r - 4.5) + abs(c - 4.5)
            score += max(0, 100 - center_dist * 10)
            
        elif action.get('type') == 'remove':
            r, c = action['coords']
            if board[r][c] == opp_colour:
                score += 200
                
        elif action.get('type') == 'trade':
            draft_card = action.get('draft_card')
            if draft_card in ['jd', 'jc', 'jh', 'js']:
                score += 300
        
        return score
    
    def _update_game_state(self, game_state):
        board = game_state.board.chips
        total_chips = sum(1 for row in board for cell in row if cell != EMPTY)
        
        if total_chips < 20:
            self.game_phase = "opening"
            self.weights['center_control'] = 2500
            self.weights['sequence_potential'] = 2000
        elif total_chips < 60:
            self.game_phase = "middle"
            self.weights['create_threat'] = 3500
            self.weights['block_threat'] = 3000
        else:
            self.game_phase = "endgame"
            self.weights['immediate_win'] = 15000
            self.weights['block_opponent_win'] = 12000
        
        self._update_threats(game_state)
    
    def _update_threats(self, game_state):
        board = game_state.board.chips
        my_colour = game_state.agents[self.id].colour
        opp_colour = game_state.agents[1-self.id].colour
        
        self.my_threats = self._find_all_threats(board, my_colour)
        self.opponent_threats = self._find_all_threats(board, opp_colour)
    
    def _find_all_threats(self, board, colour):
        threats = []
        
        for r in range(10):
            for c in range(10):
                if board[r][c] == EMPTY:
                    threat_level = self._calculate_threat_level(board, r, c, colour)
                    if threat_level > 0:
                        threats.append({
                            'position': (r, c),
                            'level': threat_level,
                            'type': self._get_threat_type(board, r, c, colour)
                        })
        
        threats.sort(key=lambda x: x['level'], reverse=True)
        return threats
    
    def _calculate_threat_level(self, board, r, c, colour):
        max_threat = 0
        
        board[r][c] = colour
        
        for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
            line_length = self._count_line_length(board, r, c, dr, dc, colour)
            if line_length >= 5:
                max_threat = 5  
                break
            elif line_length >= 4:
                max_threat = max(max_threat, 4)  
            elif line_length >= 3:
                max_threat = max(max_threat, 3)  
        
        board[r][c] = EMPTY
        
        return max_threat
    
    def _get_threat_type(self, board, r, c, colour):
        board[r][c] = colour
        
        threat_types = []
        for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
            line_length = self._count_line_length(board, r, c, dr, dc, colour)
            if line_length >= 4:
                threat_types.append(f"4-line-{dr}-{dc}")
            elif line_length >= 3:
                threat_types.append(f"3-line-{dr}-{dc}")
        
        board[r][c] = EMPTY
        
        return threat_types
    
    def _is_immediate_win(self, game_state, action):
        if action.get('type') != 'place':
            return False
            
        r, c = action.get('coords', (None, None))
        if r is None:
            return False
            
        board_copy = [row.copy() for row in game_state.board.chips]
        board_copy[r][c] = game_state.agents[self.id].colour
        
        seq_info, _ = self.rule.checkSeq(board_copy, 
                                        game_state.agents[self.id], 
                                        (r, c))
        
        centers = [(4,4), (4,5), (5,4), (5,5)]
        center_win = all(board_copy[x][y] == game_state.agents[self.id].colour for x, y in centers)
        
        return (seq_info and seq_info.get('num_seq', 0) > 0) or center_win
    
    def _block_opponent_win(self, game_state, actions):
        opp_colour = game_state.agents[1-self.id].colour
        board = game_state.board.chips
        
        critical_threats = [t for t in self.opponent_threats if t['level'] >= 4]
        
        if not critical_threats:
            return None

        for action in actions:
            if action.get('type') == 'place':
                r, c = action['coords']
                if self._blocks_critical_threat(board, r, c, critical_threats):
                    return action
            elif action.get('type') == 'remove':
                r, c = action['coords']
                if self._removes_critical_threat(board, r, c, opp_colour, critical_threats):
                    return action
        
        return None
    
    def _blocks_critical_threat(self, board, r, c, threats):
        for threat in threats:
            if threat['position'] == (r, c):
                return True
        return False
    
    def _removes_critical_threat(self, board, r, c, opp_colour, threats):
        if board[r][c] != opp_colour:
            return False
        
        for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
            if self._count_line_length(board, r, c, dr, dc, opp_colour) >= 4:
                return True
        
        return False
    
    def _greedy_select(self, game_state, actions):
        best_action = None
        best_score = float('-inf')
        
        for action in actions:
            score = self._evaluate_action_greedy(game_state, action)
            if score > best_score:
                best_score = score
                best_action = action
        
        return best_action if best_action else random.choice(actions)
    
    def _evaluate_action_greedy(self, game_state, action):
        score = 0
        board = game_state.board.chips
        my_colour = game_state.agents[self.id].colour
        opp_colour = game_state.agents[1-self.id].colour
        
        action_type = action.get('type')
        
        if action_type == 'place':
            r, c = action['coords']
            
            if self._is_immediate_win(game_state, action):
                score += self.weights['immediate_win']
            
            if self._blocks_opponent_immediate_win(board, r, c, opp_colour):
                score += self.weights['block_opponent_win']
            
            threat_created = self._calculate_threat_level(board, r, c, my_colour)
            score += threat_created * self.weights['create_threat']
            
            threat_blocked = self._calculate_threat_blocking(board, r, c, opp_colour)
            score += threat_blocked * self.weights['block_threat']
            
            center_value = self._calculate_center_value(r, c, board, my_colour)
            score += center_value * self.weights['center_control']
            
            potential = self._calculate_sequence_potential(r, c, board, my_colour)
            score += potential * self.weights['sequence_potential']
            
            position_value = self._calculate_position_value(r, c, board)
            score += position_value * self.weights['position_value']
            
            fork_value = self._calculate_fork_value(r, c, board, my_colour)
            score += fork_value * self.weights['create_threat']
            
        elif action_type == 'remove':
            r, c = action['coords']
            
            removal_value = self._calculate_removal_value(r, c, board, opp_colour)
            score += removal_value * self.weights['block_threat']
            
        elif action_type == 'trade':
            trade_value = self._calculate_trade_value(action, game_state)
            score += trade_value * self.weights['card_efficiency']
        
        tempo_value = self._calculate_tempo_value(action, game_state)
        score += tempo_value * self.weights['tempo_advantage']
        
        return score
    
    def _blocks_opponent_immediate_win(self, board, r, c, opp_colour):
        board_copy = [row.copy() for row in board]
        board_copy[r][c] = opp_colour
        
        for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
            if self._count_line_length(board_copy, r, c, dr, dc, opp_colour) >= 5:
                return True
        
        centers = [(4,4), (4,5), (5,4), (5,5)]
        if (r, c) in centers:
            opp_centers = sum(1 for x, y in centers if board[x][y] == opp_colour)
            if opp_centers >= 3:
                return True
        
        return False
    
    def _calculate_threat_blocking(self, board, r, c, opp_colour):
        blocking_value = 0
        
        for threat in self.opponent_threats:
            if threat['position'] == (r, c):
                blocking_value += threat['level'] * threat['level'] 
        
        return blocking_value
    
    def _calculate_center_value(self, r, c, board, my_colour):
        centers = [(4,4), (4,5), (5,4), (5,5)]
        
        if (r, c) not in centers:
            return 0
        
        board[r][c] = my_colour
        my_centers = sum(1 for x, y in centers if board[x][y] == my_colour)
        board[r][c] = EMPTY
        
        if my_centers == 4:
            return 1000  
        elif my_centers == 3:
            return 500
        elif my_centers == 2:
            return 200
        elif my_centers == 1:
            return 50
        
        return 0
    
    def _calculate_sequence_potential(self, r, c, board, colour):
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
                    potential += count * count  
        
        return potential
    
    def _calculate_position_value(self, r, c, board):
        center_distance = abs(r - 4.5) + abs(c - 4.5)
        base_value = max(0, 10 - center_distance)
        
        connections = 0
        for dr, dc in [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] != EMPTY:
                connections += 1
        
        edge_bonus = 0
        if r in [0, 9] or c in [0, 9]:
            edge_bonus = 3
        if (r, c) in [(0,0), (0,9), (9,0), (9,9)]:
            edge_bonus = 5
        
        return base_value + connections * 2 + edge_bonus
    
    def _calculate_fork_value(self, r, c, board, colour):

        board[r][c] = colour
        
        threats_created = 0
        for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
            if self._count_line_length(board, r, c, dr, dc, colour) >= 3:
                threats_created += 1
        
        board[r][c] = EMPTY
        
        if threats_created >= 2:
            return threats_created * threats_created * 100
        
        return 0
    
    def _calculate_removal_value(self, r, c, board, opp_colour):
        if board[r][c] != opp_colour:
            return -1000  
        
        value = 0
        
        for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
            line_length = self._count_line_length(board, r, c, dr, dc, opp_colour)
            if line_length >= 4:
                value += 100  
            elif line_length >= 3:
                value += 50  
            elif line_length >= 2:
                value += 20   
        
        for threat in self.opponent_threats:
            threat_pos = threat['position']
            if self._affects_threat(r, c, threat_pos, board, opp_colour):
                value += threat['level'] * 30
        
        return value
    
    def _affects_threat(self, remove_r, remove_c, threat_r, threat_c, board, opp_colour):
        for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
            for i in range(-4, 5):
                check_r, check_c = threat_r + dr*i, threat_c + dc*i
                if (check_r, check_c) == (remove_r, remove_c):
                    return True
        return False
    
    def _calculate_trade_value(self, action, game_state):
        play_card = action.get('play_card')
        draft_card = action.get('draft_card')
        
        value = 0
        board = game_state.board.chips
        
        jack_values = {'jd': 30, 'jc': 30, 'jh': 25, 'js': 25}
        
        if draft_card in jack_values:
            value += jack_values[draft_card]
        
        if play_card in jack_values:
            value -= jack_values[play_card]
        
        if self._is_dead_card(play_card, board):
            value += 20
        
        if self._is_strategic_card(draft_card, board):
            value += 15
        
        return value
    
    def _is_dead_card(self, card, board):
        if card in ['jd', 'jc', 'jh', 'js']:
            return False
        
        positions = COORDS.get(card, [])
        return all(board[r][c] != EMPTY for r, c in positions)
    
    def _is_strategic_card(self, card, board):
        if card in ['jd', 'jc', 'jh', 'js']:
            return True
        
        positions = COORDS.get(card, [])
        centers = [(4,4), (4,5), (5,4), (5,5)]
        
        for r, c in positions:
            if board[r][c] == EMPTY:
                if (r, c) in centers:
                    return True
                for threat in self.my_threats:
                    if threat['position'] == (r, c):
                        return True
        
        return False
    
    def _calculate_tempo_value(self, action, game_state):
        if action.get('type') == 'place':
            r, c = action['coords']
            my_colour = game_state.agents[self.id].colour
            
            threat_level = self._calculate_threat_level(game_state.board.chips, r, c, my_colour)
            if threat_level >= 3:
                return 50  
            
            opp_colour = game_state.agents[1-self.id].colour
            if self._blocks_opponent_immediate_win(game_state.board.chips, r, c, opp_colour):
                return 30 
        
        return 0
    
    def _count_line_length(self, board, r, c, dr, dc, colour):
        count = 1
        
        for i in range(1, 5):
            nr, nc = r + dr*i, c + dc*i
            if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == colour:
                count += 1
            else:
                break
        
        for i in range(1, 5):
            nr, nc = r - dr*i, c - dc*i
            if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == colour:
                count += 1
            else:
                break
        
        return count 