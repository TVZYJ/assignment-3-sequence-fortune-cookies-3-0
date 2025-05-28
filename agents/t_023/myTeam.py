from template import Agent
import time
from Sequence.sequence_model import SequenceGameRule as GameRule
from Sequence.sequence_model import COORDS
from Sequence.sequence_utils import EMPTY
import random
import math

class myAgent(Agent):
    def __init__(self, _id):
        super().__init__(_id)
        self.id = _id
        self.rule = GameRule(2)
        self.TIME_LIMIT = 0.95

        self.eval_cache = {}
        self.killer_moves = {}  # depth -> [killer1, killer2]
        self.history_table = {} 
        self.pv_table = {} 
        
        self.weights = {
            'sequence': 2000,
            'center': 1500,
            'threat': 1200,
            'potential': 800,
            'blocking': 1000,
            'position': 400,
            'mobility': 300,
            'tempo': 600
        }

        self.game_phase = "opening"
        
    def SelectAction(self, actions, game_state):
        turn_start = time.time()
        
        for action in actions:
            if self._is_winning_move(game_state, action):
                return action

        critical_block = self._find_critical_blocks_fast(game_state, actions)
        if critical_block:
            return critical_block
        
        dead_trade = self._handle_dead_cards_fast(game_state, actions)
        if dead_trade:
            return dead_trade
        
        return self._fast_action_selection(game_state, actions, turn_start)
    
    def _update_game_phase(self, game_state):
        board = game_state.board.chips
        total_chips = sum(1 for row in board for cell in row if cell != EMPTY)
        
        if total_chips < 20:
            self.game_phase = "opening"
            self.weights['center'] = 1800
            self.weights['potential'] = 1000
            self.weights['position'] = 600
        elif total_chips < 60:
            self.game_phase = "middle"
            self.weights['threat'] = 1500
            self.weights['blocking'] = 1200
            self.weights['tempo'] = 800
        else:
            self.game_phase = "endgame"
            self.weights['sequence'] = 2500
            self.weights['threat'] = 1800
            self.weights['blocking'] = 1500
    
    def _is_winning_move(self, game_state, action):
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
    
    def _find_critical_blocks_fast(self, game_state, actions):
        opp_colour = game_state.agents[1-self.id].colour
        board = game_state.board.chips
        
        for action in actions:
            if action.get('type') == 'place':
                r, c = action['coords']
              
                if self._quick_blocks_opponent_win(board, r, c, opp_colour):
                    return action
        
        return None
    
    def _quick_blocks_opponent_win(self, board, r, c, opp_colour):

        centers = [(4,4), (4,5), (5,4), (5,5)]
        if (r, c) in centers:
            opp_centers = sum(1 for x, y in centers if board[x][y] == opp_colour)
            if opp_centers >= 3:
                return True

        board_copy = [row.copy() for row in board]
        board_copy[r][c] = opp_colour
        
        for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
            count = 1
     
            nr, nc = r + dr, c + dc
            while 0 <= nr < 10 and 0 <= nc < 10 and board_copy[nr][nc] == opp_colour:
                count += 1
                nr += dr
                nc += dc
   
            nr, nc = r - dr, c - dc
            while 0 <= nr < 10 and 0 <= nc < 10 and board_copy[nr][nc] == opp_colour:
                count += 1
                nr -= dr
                nc -= dc
            
            if count >= 5:
                return True
        
        return False
    
    def _handle_dead_cards_fast(self, game_state, actions):
     
        board = game_state.board.chips
        
        for action in actions:
            if action.get('type') == 'trade':
                play_card = action.get('play_card')
                draft_card = action.get('draft_card')
                
            
                if play_card not in ['jd', 'jc', 'jh', 'js']:
                    positions = COORDS.get(play_card, [])
                    if positions and all(board[r][c] != EMPTY for r, c in positions):
                    
                        if draft_card in ['jd', 'jc', 'jh', 'js']:
                            return action
        
        return None
    
    def _fast_action_selection(self, game_state, actions, turn_start):
 
        best_action = None
        best_score = float('-inf')
 
        for action in actions:
            if time.time() - turn_start > 0.8: 
                break
                
            score = self._quick_evaluate_simple(game_state, action)
            if score > best_score:
                best_score = score
                best_action = action
        
        return best_action if best_action else actions[0]
    
    def _quick_evaluate_simple(self, state, action):
      
        score = 0
        board = state.board.chips
        my_colour = state.agents[self.id].colour
        opp_colour = state.agents[1-self.id].colour
        
        if action.get('type') == 'place':
            r, c = action['coords']
            
            centers = [(4,4), (4,5), (5,4), (5,5)]
            if (r, c) in centers:
                score += 1000
            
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
                    score += 500
                elif count >= 3:
                    score += 200
                elif count >= 2:
                    score += 50

            center_dist = abs(r - 4.5) + abs(c - 4.5)
            score += max(0, 50 - center_dist * 5)
            
        elif action.get('type') == 'remove':
            r, c = action['coords']
            if board[r][c] == opp_colour:
                score += 100
                
        elif action.get('type') == 'trade':
            draft_card = action.get('draft_card')
            if draft_card in ['jd', 'jc', 'jh', 'js']:
                score += 200
        
        return score
    
    def _enhanced_minimax_search(self, game_state, actions, turn_start):
    
        action_scores = []
        for action in actions:
            score = self._quick_evaluate(game_state, action)
            action_scores.append((action, score))
        
        action_scores.sort(key=lambda x: x[1], reverse=True)
        
        elapsed = time.time() - turn_start
        remaining = self.TIME_LIMIT - elapsed
        
        if remaining < 0.1:
            return action_scores[0][0]
        
        if remaining > 0.8:
            max_depth = 6
        elif remaining > 0.6:
            max_depth = 5
        elif remaining > 0.4:
            max_depth = 4
        else:
            max_depth = 3
        
        best_action = action_scores[0][0]
        
        for depth in range(1, max_depth + 1):
            if time.time() - turn_start > self.TIME_LIMIT - 0.05:
                break
                
            try:
                action = self._minimax_with_pruning(
                    game_state, depth, float('-inf'), float('inf'), 
                    True, turn_start, actions
                )
                if action:
                    best_action = action
                    self.pv_table[depth] = action
            except TimeoutError:
                break
        
        return best_action
    
    def _minimax_with_pruning(self, state, depth, alpha, beta, maximizing, start_time, root_actions=None):

        if time.time() - start_time > self.TIME_LIMIT - 0.05:
            raise TimeoutError()
            
        if depth == 0 or self.rule.gameEnds():
            return self._evaluate_state(state)
        
        if maximizing:
            if root_actions: 
                best_action = None
                best_value = float('-inf')
        
                sorted_actions = self._order_actions(root_actions, state, self.id)
                
                for action in sorted_actions:
                    self._apply_action(state, action, self.id)
                    value = self._minimax_with_pruning(state, depth-1, alpha, beta, False, start_time)
                    self._undo_action(state, action, self.id)
                    
                    if value > best_value:
                        best_value = value
                        best_action = action
                    
                    alpha = max(alpha, value)
                    if beta <= alpha:
               
                        self._record_killer_move(depth, action)
                        break
                
                return best_action
            else:
                max_eval = float('-inf')
                actions = self.rule.getLegalActions(state, self.id)
                actions = self._order_actions(actions, state, self.id)
                
                for action in actions:
                    self._apply_action(state, action, self.id)
                    eval = self._minimax_with_pruning(state, depth-1, alpha, beta, False, start_time)
                    self._undo_action(state, action, self.id)
                    
                    max_eval = max(max_eval, eval)
                    alpha = max(alpha, eval)
                    
                    if beta <= alpha:
                        self._record_killer_move(depth, action)
                        break
                
                return max_eval
        else:
            min_eval = float('inf')
            opp_id = 1 - self.id
 
            self._ensure_opponent_hand(state, opp_id)
            
            actions = self.rule.getLegalActions(state, opp_id)
            actions = self._order_actions(actions, state, opp_id)
            
            for action in actions:
                self._apply_action(state, action, opp_id)
                eval = self._minimax_with_pruning(state, depth-1, alpha, beta, True, start_time)
                self._undo_action(state, action, opp_id)
                
                min_eval = min(min_eval, eval)
                beta = min(beta, eval)
                
                if beta <= alpha:
                    self._record_killer_move(depth, action)
                    break
            
            return min_eval
    
    def _quick_evaluate(self, state, action):
        score = 0
        board = state.board.chips
        my_colour = state.agents[self.id].colour
        opp_colour = state.agents[1-self.id].colour
        
        if action.get('type') == 'place':
            r, c = action['coords']
            
            potential = self._calculate_sequence_potential(r, c, board, my_colour)
            score += potential * self.weights['potential']
            
            centers = [(4,4), (4,5), (5,4), (5,5)]
            if (r, c) in centers:
                score += self.weights['center']
            
            threats = self._calculate_threats_created(r, c, board, my_colour)
            score += threats * self.weights['threat']
            
            blocking = self._calculate_blocking_value(r, c, board, opp_colour)
            score += blocking * self.weights['blocking']
            
            position_value = self._calculate_position_value(r, c, board)
            score += position_value * self.weights['position']
            
        elif action.get('type') == 'remove':
            r, c = action['coords']
            removal_value = self._calculate_removal_value(r, c, board, opp_colour)
            score += removal_value * self.weights['blocking']
            
        elif action.get('type') == 'trade':
            trade_value = self._calculate_trade_value(action, state)
            score += trade_value * 100
        
        return score
    
    def _evaluate_state(self, state):
        board_hash = self._get_board_hash(state)
        if board_hash in self.eval_cache:
            return self.eval_cache[board_hash]
        
        my_agent = state.agents[self.id]
        opp_agent = state.agents[1-self.id]
        
        score = 0
        
        seq_diff = my_agent.completed_seqs - opp_agent.completed_seqs
        score += seq_diff * self.weights['sequence']
        
        center_score = self._evaluate_center_control(state.board.chips, my_agent.colour, opp_agent.colour)
        score += center_score * self.weights['center']
        
        threat_score = self._evaluate_threats(state.board.chips, my_agent.colour, opp_agent.colour)
        score += threat_score * self.weights['threat']
        
        position_score = self._evaluate_position_control(state.board.chips, my_agent.colour, opp_agent.colour)
        score += position_score * self.weights['position']
        
        my_mobility = len(self.rule.getLegalActions(state, self.id))
        opp_mobility = len(self.rule.getLegalActions(state, 1-self.id))
        mobility_score = my_mobility - opp_mobility
        score += mobility_score * self.weights['mobility']
        
        tempo_score = self._evaluate_tempo(state)
        score += tempo_score * self.weights['tempo']
        
        self.eval_cache[board_hash] = score
        return score
    
    def _evaluate_center_control(self, board, my_colour, opp_colour):
  
        centers = [(4,4), (4,5), (5,4), (5,5)]
        my_centers = sum(1 for r, c in centers if board[r][c] == my_colour)
        opp_centers = sum(1 for r, c in centers if board[r][c] == opp_colour)
        
        if my_centers == 4:
            return 1000  
        elif my_centers == 3:
            return 500
        elif my_centers == 2:
            return 200
        elif my_centers == 1:
            return 50
        
        if opp_centers == 4:
            return -1000
        elif opp_centers == 3:
            return -500
        elif opp_centers == 2:
            return -200
        elif opp_centers == 1:
            return -50
        
        return 0
    
    def _evaluate_threats(self, board, my_colour, opp_colour):
        my_threats = self._count_all_threats(board, my_colour)
        opp_threats = self._count_all_threats(board, opp_colour)
        
        return my_threats - opp_threats * 1.2 
    
    def _count_all_threats(self, board, colour):
        threats = 0
        for r in range(10):
            for c in range(10):
                if board[r][c] == EMPTY:
                    board[r][c] = colour
                    for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
                        if self._count_line_length(board, r, c, dr, dc, colour) >= 4:
                            threats += 2  
                        elif self._count_line_length(board, r, c, dr, dc, colour) >= 3:
                            threats += 1 
                    board[r][c] = EMPTY
        
        return threats
    
    def _evaluate_position_control(self, board, my_colour, opp_colour):
  
        score = 0
        
        for r in range(10):
            for c in range(10):
                if board[r][c] == my_colour:
                    position_importance = self._get_position_importance(r, c)
                    score += position_importance
                elif board[r][c] == opp_colour:
                    position_importance = self._get_position_importance(r, c)
                    score -= position_importance
        
        return score
    
    def _get_position_importance(self, r, c):
      
        centers = [(4,4), (4,5), (5,4), (5,5)]
        
        if (r, c) in centers:
            return 10
      
        center_distance = min(abs(r-4.5) + abs(c-4.5), 8)
        importance = max(1, 8 - center_distance)
        
        if r in [0, 9] or c in [0, 9]:
            importance += 2
        
        return importance
    
    def _evaluate_tempo(self, state):
     
        my_agent = state.agents[self.id]
        opp_agent = state.agents[1-self.id]
       
        my_progress = my_agent.completed_seqs * 10
        opp_progress = opp_agent.completed_seqs * 10
        
        board = state.board.chips
        my_threats = self._count_all_threats(board, my_agent.colour)
        opp_threats = self._count_all_threats(board, opp_agent.colour)
        
        my_progress += my_threats
        opp_progress += opp_threats
        
        return my_progress - opp_progress
    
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
    
    def _calculate_threats_created(self, r, c, board, colour):
     
        threats = 0
    
        board[r][c] = colour
        
        for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
            line_length = self._count_line_length(board, r, c, dr, dc, colour)
            if line_length >= 4:
                threats += 3  
            elif line_length >= 3:
                threats += 1 
        
        board[r][c] = EMPTY
        
        return threats
    
    def _calculate_blocking_value(self, r, c, board, opp_colour):
  
        blocking_value = 0
        
        for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
            for offset in range(-4, 1):
                window = [(r + dr*(offset+i), c + dc*(offset+i)) for i in range(5)]
                if all(0 <= x < 10 and 0 <= y < 10 for x, y in window):
                    values = [board[x][y] for x, y in window]
                    opp_count = values.count(opp_colour)
                    empty_count = values.count(EMPTY)
                    
                    if opp_count >= 3 and empty_count <= 2 and (r, c) in window:
                        blocking_value += opp_count * opp_count
        
        return blocking_value
    
    def _calculate_position_value(self, r, c, board):
        value = self._get_position_importance(r, c)
        
        connections = 0
        for dr, dc in [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] != EMPTY:
                connections += 1
        
        return value + connections * 2
    
    def _calculate_removal_value(self, r, c, board, opp_colour):

        if board[r][c] != opp_colour:
            return -100
        value = 0

        for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
            line_length = self._count_line_length(board, r, c, dr, dc, opp_colour)
            if line_length >= 4:
                value += 50
            elif line_length >= 3:
                value += 20
            elif line_length >= 2:
                value += 5
        
        return value
    
    def _calculate_trade_value(self, action, state):
        play_card = action.get('play_card')
        draft_card = action.get('draft_card')
        
        value = 0
        jack_values = {'jd': 25, 'jc': 25, 'jh': 20, 'js': 20}
        
        if draft_card in jack_values:
            value += jack_values[draft_card]
        
        if play_card in jack_values:
            value -= jack_values[play_card]
        
        board = state.board.chips
        if self._is_dead_card(play_card, board):
            value += 15
        
        if self._is_useful_card(draft_card, board):
            value += 10
        
        return value
    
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
    
    def _order_actions(self, actions, state, player_id):
      
        scored_actions = []
        
        for action in actions:
            score = 0
            
            action_key = self._get_action_key(action)
            if action_key in self.history_table:
                score += self.history_table[action_key]
            
            if player_id in self.killer_moves:
                if action in self.killer_moves[player_id]:
                    score += 1000
            
            if action in self.pv_table.values():
                score += 2000
            
            if player_id == self.id:
                score += self._quick_evaluate(state, action)
            
            scored_actions.append((action, score))
        
        scored_actions.sort(key=lambda x: x[1], reverse=True)
        
        return [action for action, _ in scored_actions]
    
    def _record_killer_move(self, depth, action):

        if depth not in self.killer_moves:
            self.killer_moves[depth] = []
        
        if action not in self.killer_moves[depth]:
            self.killer_moves[depth].append(action)
            if len(self.killer_moves[depth]) > 2:
                self.killer_moves[depth].pop(0)
    
    def _apply_action(self, state, action, agent_id):
       
        agent = state.agents[agent_id]
        board = state.board.chips
        
        if action['type'] == 'trade':
            return
        
        r, c = action['coords']
        if action['type'] == 'place':
            board[r][c] = agent.colour
        elif action['type'] == 'remove':
            board[r][c] = EMPTY
    
    def _undo_action(self, state, action, agent_id):
    
        agent = state.agents[agent_id]
        board = state.board.chips
        
        if action['type'] == 'trade':
            return
        
        r, c = action['coords']
        if action['type'] == 'place':
            board[r][c] = EMPTY
        elif action['type'] == 'remove':
            board[r][c] = state.agents[1-agent_id].colour
    
    def _ensure_opponent_hand(self, state, opp_id):

        agent = state.agents[opp_id]
        
        if not hasattr(agent, 'hand') or not agent.hand:
            full_deck = [r + s for r in '23456789tjqka' for s in 'dchs']
            used = [v for row in state.board.chips for v in row if v and v != 'jk']
            used += state.deck.discards if hasattr(state.deck, 'discards') else []
            
            remaining = [c for c in full_deck if c not in used]
            if len(remaining) >= 6:
                agent.hand = random.sample(remaining, 6)
            else:
                agent.hand = remaining + random.sample(full_deck, 6 - len(remaining))
    
    def _get_board_hash(self, state):
 
        return tuple(tuple(row) for row in state.board.chips)
    
    def _get_action_key(self, action):
       
        return (
            action.get('type'),
            action.get('play_card'),
            action.get('draft_card'),
            action.get('coords')
        ) 