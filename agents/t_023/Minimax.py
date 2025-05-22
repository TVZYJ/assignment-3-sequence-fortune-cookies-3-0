from template import Agent
from Sequence.sequence_utils import EMPTY
from Sequence.sequence_model import SequenceGameRule, COORDS
import math
import random
from copy import deepcopy
import time

class myAgent(Agent):
    def __init__(self, _id):
        super().__init__(_id)
        self.last_opponent_moves = [] 
        self.opponent_intent = None
        self.rule = SequenceGameRule(2)
        self.last_opponent_draft = None

    def SelectAction(self, actions, game_state):
        opp_id = (self.id + 1) % 2
        opp_last = game_state.agents[opp_id].last_action
        if opp_last and 'coords' in opp_last:
            self.last_opponent_moves.append(opp_last['coords'])
            if len(self.last_opponent_moves) > 3:
                self.last_opponent_moves.pop(0)
            if opp_last.get('draft_card'):
                self.last_opponent_draft = opp_last['draft_card']

        self.opponent_intent = self.infer_opponent_goal(game_state)

        start_time = time.time()
        depth = 3
        best_action = None
        best_value = -math.inf
        for action in actions:
            next_state = self.simulate_action(game_state, action, self.id)
            if next_state.board.chips == game_state.board.chips:
                continue
            value = self.minimax(next_state, depth - 1, False, start_time, 0.9, -math.inf, math.inf)
            if time.time() - start_time > 0.9:
                print("[Debug] Timeout reached during minimax search. Falling back to heuristic.")
                break
            if value > best_value:
                best_value = value
                best_action = action
        if best_action:
            print("[Debug] Minimax selected action:", best_action)
        else:
            print("[Debug] Minimax failed. Falling back to heuristic.")
        return best_action or self.heuristic_select(actions, game_state)

    def minimax(self, state, depth, maximizing, start_time, time_limit, alpha, beta):
        if time.time() - start_time > time_limit or depth == 0:
            return self.evaluate_state(state, self.id if maximizing else (self.id + 1) % 2)

        agent_id = self.id if maximizing else (self.id + 1) % 2
        legal_actions = self.rule.getLegalActions(state, agent_id)
        if maximizing:
            max_eval = -math.inf
            for action in legal_actions:
                new_state = self.simulate_action(state, action, agent_id)
                if new_state.board.chips == state.board.chips:
                    continue
                eval = self.minimax(new_state, depth - 1, False, start_time, time_limit, alpha, beta)
                max_eval = max(max_eval, eval)
                alpha = max(alpha, eval)
                if beta <= alpha:
                    break
            return max_eval
        else:
            min_eval = math.inf
            for action in legal_actions:
                new_state = self.simulate_action(state, action, agent_id)
                if new_state.board.chips == state.board.chips:
                    continue
                eval = self.minimax(new_state, depth - 1, True, start_time, time_limit, alpha, beta)
                min_eval = min(min_eval, eval)
                beta = min(beta, eval)
                if beta <= alpha:
                    break
            return min_eval

    def simulate_action(self, game_state, action, agent_id):
        try:
            return self.rule.generateSuccessor(deepcopy(game_state), action, agent_id)
        except:
            return deepcopy(game_state)

    def infer_opponent_goal(self, game_state):
        if not self.last_opponent_moves:
            return None

        board = game_state.board.chips
        opp_id = (self.id + 1) % 2
        opp_color = game_state.agents[opp_id].colour

        potential_targets = {}
        for r, c in self.last_opponent_moves:
            for dr, dc in [(1,0),(0,1),(1,1),(1,-1)]:
                for i in range(-4,1):
                    line = [(r + (i+j)*dr, c + (i+j)*dc) for j in range(5)]
                    if all(0 <= x < 10 and 0 <= y < 10 for x, y in line):
                        count = sum(1 for x, y in line if board[x][y] == opp_color)
                        empties = [(x, y) for x, y in line if board[x][y] == EMPTY]
                        if count >= 2 and empties:
                            for pos in empties:
                                potential_targets[pos] = potential_targets.get(pos, 0) + count
        if not potential_targets:
            return None
        return max(potential_targets.items(), key=lambda x: x[1])[0]

    def evaluate_state(self, state, player_id):
        return sum(self.evaluate_action({'type': 'place', 'coords': (r, c)}, state, is_opponent=(player_id != self.id))
                   for r in range(10) for c in range(10) if state.board.chips[r][c] == EMPTY)

    def heuristic_select(self, actions, game_state):
        best_action = None
        best_score = -math.inf
        for action in actions:
            score = self.evaluate_action(action, game_state)
            if score > best_score:
                best_score = score
                best_action = action
        return best_action or random.choice(actions)

    def evaluate_action(self, action, game_state, is_opponent=False):
        board = game_state.board.chips
        player_id = (self.id + 1) % 2 if is_opponent else self.id
        myc = game_state.agents[player_id].colour
        coords = action.get('coords')
        score = 0
        center = [(4,4), (4,5), (5,4), (5,5)]

        if action['type'] == 'place' and coords:
            r, c = coords
            board2 = [row.copy() for row in board]
            board2[r][c] = myc

            held_centers = sum(1 for x, y in center if (x, y) == (r, c) or board2[x][y] == myc)
            if held_centers == 4:
                score += 100

            plr_state = game_state.agents[player_id]
            seq_info, _ = self.rule.checkSeq(board2, plr_state, (r, c))
            if seq_info and seq_info['num_seq'] > 0:
                score += 50 * seq_info['num_seq']

            score += self.connected_score(r, c, board, myc)
            score += self.open_end_bonus(r, c, board, myc)

            draft = action.get('draft_card')
            if draft:
                if draft in ['jd', 'jc']:
                    score += 8
                elif draft in ['js', 'jh']:
                    score += 6

        elif action['type'] == 'remove' and coords:
            r, c = coords
            board2 = [row.copy() for row in board]
            board2[r][c] = EMPTY

            opp_id = (player_id + 1) % 2
            opp_state = game_state.agents[opp_id]
            seq_info, _ = self.rule.checkSeq(board2, opp_state, (r, c))
            if seq_info and seq_info['num_seq'] > 0:
                score += 40 * seq_info['num_seq']
            else:
                score += 5

        elif action['type'] == 'trade' and not is_opponent:
            hand = game_state.agents[player_id].hand
            dead = [card for card in hand if all(board[r][c] != EMPTY for r, c in COORDS.get(card, []))]
            if action.get('play_card') in dead:
                score += 10
            else:
                score -= 2

        return score

    def connected_score(self, r, c, board, color):
        score = 0
        for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
            forward = self.count_connected(r, c, dr, dc, board, color)
            backward = self.count_connected(r, c, -dr, -dc, board, color)
            total = 1 + forward + backward
            score += total ** 2
        return score

    def open_end_bonus(self, r, c, board, color):
        bonus = 0
        for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
            if self.check_empty(r, c, dr, dc, board) and self.check_empty(r, c, -dr, -dc, board):
                bonus += 3
        return bonus

    def count_connected(self, r, c, dr, dc, board, color):
        cnt = 0
        for i in range(1, 5):
            nr, nc = r + dr*i, c + dc*i
            if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == color:
                cnt += 1
            else:
                break
        return cnt

    def check_empty(self, r, c, dr, dc, board):
        nr, nc = r + dr, c + dc
        return 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == EMPTY
