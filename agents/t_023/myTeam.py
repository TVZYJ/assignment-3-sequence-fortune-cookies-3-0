from template import Agent
import time
from Sequence.sequence_model import SequenceGameRule as GameRule
from Sequence.sequence_model import COORDS
from Sequence.sequence_utils import EMPTY
import random
import math
from collections import defaultdict

class myAgent(Agent):
    def __init__(self, _id):
        super().__init__(_id)
        self.id = _id
        self.rule = GameRule(2)
        self.TIME_LIMIT = 0.9
        
        self.eval_cache = {}
        self.killer_moves = [[] for _ in range(6)]

        self.weights = {
            'win': 50000,                
            'block_win': 40000,          
            'sequence_4': 8000,         
            'sequence_3': 3000,         
            'sequence_2': 800,          
            'center_control': 5000,    
            'position_value': 300,      
            'blocking': 2000,         
            'jack_value': 1500,         
        }
      
        self.position_values = self._precompute_position_values()
        
   
        self.move_count = 0
        
    def _precompute_position_values(self):
    
        values = [[0 for _ in range(10)] for _ in range(10)]
        
        centers = [(4,4), (4,5), (5,4), (5,5)]
        for r, c in centers:
            values[r][c] = 100
        
        for r in range(10):
            for c in range(10):
                if (r, c) not in centers:
                  
                    min_dist = min(abs(r-cr) + abs(c-cc) for cr, cc in centers)
                    values[r][c] = max(5, 50 - min_dist * 5)
                  
                    if (r in [0, 9] and c in [0, 9]):
                        values[r][c] += 15
                    
                    elif r in [0, 9] or c in [0, 9]:
                        values[r][c] += 8
        
        return values
    
    def SelectAction(self, actions, game_state):
  
        start_time = time.time()
        self.move_count += 1
        
        if not actions:
            return None
        
        try:
        
            win_action = self._find_winning_move(actions, game_state)
            if win_action:
                return win_action
            
            block_action = self._find_blocking_move(actions, game_state)
            if block_action:
                return block_action
            
            trade_action = self._handle_dead_card_trade(actions, game_state)
            if trade_action:
                return trade_action
            
            return self._safe_search(actions, game_state, start_time)
            
        except Exception as e:
          
            return self._emergency_action_selection(actions, game_state)
    
    def _find_winning_move(self, actions, game_state):
        my_colour = game_state.agents[self.id].colour
        
        for action in actions:
            if action.get('type') == 'place':
                r, c = action['coords']
                
                board_copy = [row.copy() for row in game_state.board.chips]
                board_copy[r][c] = my_colour
                
                try:
                    seq_info, _ = self.rule.checkSeq(board_copy, game_state.agents[self.id], (r, c))
                    if seq_info and seq_info.get('num_seq', 0) > 0:
                     
                        current_seqs = game_state.agents[self.id].completed_seqs
                        if current_seqs + seq_info['num_seq'] >= 2:
                            return action
                    
                    centers = [(4,4), (4,5), (5,4), (5,5)]
                    if all(board_copy[x][y] == my_colour for x, y in centers):
                        return action
                except:
                    continue
        
        return None
    
    def _find_blocking_move(self, actions, game_state):
        opp_colour = game_state.agents[1-self.id].colour
        opp_agent = game_state.agents[1-self.id]
        
        for action in actions:
            if action.get('type') in ['place', 'remove']:
                r, c = action['coords']
                
                centers = [(4,4), (4,5), (5,4), (5,5)]
                if (r, c) in centers:
                    opp_centers = sum(1 for x, y in centers 
                                    if game_state.board.chips[x][y] == opp_colour)
                    if opp_centers >= 3:
                        return action
                
                if action.get('type') == 'place':
                    try:
                        if self._blocks_opponent_sequence_win(game_state, action, opp_agent):
                            return action
                    except:
                        continue
        
        return None
    
    def _blocks_opponent_sequence_win(self, game_state, action, opp_agent):
  
        r, c = action['coords']
        board = game_state.board.chips
        opp_colour = opp_agent.colour
        
        board_copy = [row.copy() for row in board]
        board_copy[r][c] = opp_colour
        
        try:
            seq_info, _ = self.rule.checkSeq(board_copy, opp_agent, (r, c))
            if seq_info and seq_info.get('num_seq', 0) > 0:
                current_seqs = opp_agent.completed_seqs
                if current_seqs + seq_info['num_seq'] >= 2:
                    return True
        except:
            pass
        
        return False
    
    def _handle_dead_card_trade(self, actions, game_state):
    
        trade_actions = [a for a in actions if a.get('type') == 'trade' and a.get('play_card')]
        
        if not trade_actions:
            return None
        
        for action in trade_actions:
            draft_card = action.get('draft_card')
            if draft_card in ['jd', 'jc', 'jh', 'js']:
                return action
        
        board = game_state.board.chips
        for action in trade_actions:
            draft_card = action.get('draft_card')
            if self._is_useful_card(draft_card, board):
                return action
        
        return trade_actions[0] if trade_actions else None
    
    def _is_useful_card(self, card, board):
      
        if card in ['jd', 'jc', 'jh', 'js']:
            return True
        
        positions = COORDS.get(card, [])
        return any(board[r][c] == EMPTY for r, c in positions)
    
    def _safe_search(self, actions, game_state, start_time):
   
        best_action = actions[0]
        
        try:
            sorted_actions = self._quick_sort_actions(actions, game_state)
        except:
            sorted_actions = actions
        
        max_depth = 3  
        
        for depth in range(1, max_depth + 1):
            if time.time() - start_time > self.TIME_LIMIT - 0.1:
                break
            
            try:
                action = self._limited_minimax(game_state, depth, sorted_actions[:10], start_time)
                if action:
                    best_action = action
            except:
                break
        
        return best_action
    
    def _quick_sort_actions(self, actions, game_state):
        
        scored_actions = []
        for action in actions:
            try:
                score = self._quick_evaluate_action(action, game_state)
                scored_actions.append((action, score))
            except:
                scored_actions.append((action, 0))
        
        scored_actions.sort(key=lambda x: x[1], reverse=True)
        return [action for action, _ in scored_actions]
    
    def _quick_evaluate_action(self, action, game_state):
      
        score = 0
        
        try:
            if action.get('type') == 'place':
                r, c = action['coords']
                
                # 位置价值
                score += self.position_values[r][c]
                
                # 中心控制
                centers = [(4,4), (4,5), (5,4), (5,5)]
                if (r, c) in centers:
                    score += self.weights['center_control']
                
                # 序列潜力
                potential = self._calculate_sequence_potential_safe(r, c, game_state)
                score += potential
                
            elif action.get('type') == 'remove':
                score += self.weights['blocking']
                
            elif action.get('type') == 'trade':
                draft_card = action.get('draft_card')
                if draft_card in ['jd', 'jc', 'jh', 'js']:
                    score += self.weights['jack_value']
        except:
            pass
        
        return score
    
    def _calculate_sequence_potential_safe(self, r, c, game_state):

        try:
            board = game_state.board.chips
            my_colour = game_state.agents[self.id].colour
            potential = 0
            
            directions = [(1,0), (0,1), (1,1), (1,-1)]
            
            for dr, dc in directions:
             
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
                    potential += self.weights['sequence_4']
                elif count >= 3:
                    potential += self.weights['sequence_3']
                elif count >= 2:
                    potential += self.weights['sequence_2']
            
            return potential
        except:
            return 0
    
    def _limited_minimax(self, state, depth, actions, start_time):
      
        best_action = None
        best_score = float('-inf')
        
        for action in actions:
            if time.time() - start_time > self.TIME_LIMIT - 0.05:
                break
            
            try:
                score = self._evaluate_action_simple(state, action)
                if score > best_score:
                    best_score = score
                    best_action = action
            except:
                continue
        
        return best_action
    
    def _evaluate_action_simple(self, state, action):

        try:
          
            new_state = self._apply_action_safe(state, action)
            score = self._evaluate_state_simple(new_state)
            return score
        except:
            return 0
    
    def _apply_action_safe(self, state, action):

        try:
         
            new_state = type('State', (), {})()
            new_state.board = type('Board', (), {})()
            new_state.board.chips = [row.copy() for row in state.board.chips]
            new_state.agents = [agent for agent in state.agents]
            
            if action['type'] == 'trade':
                return new_state
            
            r, c = action['coords']
            agent = state.agents[self.id]
            
            if action['type'] == 'place':
                new_state.board.chips[r][c] = agent.colour
            elif action['type'] == 'remove':
                new_state.board.chips[r][c] = EMPTY
            
            return new_state
        except:
            return state
    
    def _evaluate_state_simple(self, state):

        try:
            my_agent = state.agents[self.id]
            opp_agent = state.agents[1-self.id]
            
            score = 0
            seq_diff = my_agent.completed_seqs - opp_agent.completed_seqs
            score += seq_diff * self.weights['win']
            
            centers = [(4,4), (4,5), (5,4), (5,5)]
            my_centers = sum(1 for r, c in centers if state.board.chips[r][c] == my_agent.colour)
            opp_centers = sum(1 for r, c in centers if state.board.chips[r][c] == opp_agent.colour)
            
            center_values = {0: 0, 1: 1000, 2: 3000, 3: 8000, 4: 20000}
            my_score = center_values.get(my_centers, 0)
            opp_score = center_values.get(opp_centers, 0)
            score += my_score - opp_score
            
            for r in range(10):
                for c in range(10):
                    if state.board.chips[r][c] == my_agent.colour:
                        score += self.position_values[r][c]
                    elif state.board.chips[r][c] == opp_agent.colour:
                        score -= self.position_values[r][c]
            
            return score
        except:
            return 0
    
    def _emergency_action_selection(self, actions, game_state):
 
        try:
         
            centers = [(4,4), (4,5), (5,4), (5,5)]
            for action in actions:
                if action.get('type') == 'place':
                    r, c = action['coords']
                    if (r, c) in centers:
                        return action
            
            for action in actions:
                if action.get('type') == 'trade':
                    draft_card = action.get('draft_card')
                    if draft_card in ['jd', 'jc', 'jh', 'js']:
                        return action
            
            return random.choice(actions)
        except:
            return actions[0] if actions else None 