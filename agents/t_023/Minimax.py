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
        chosen = self.minimax_select(actions, game_state, start_time, time_limit=0.9)
        if chosen:
            print("[Agent] Using minimax result")
            return chosen

        return self.heuristic_select(actions, game_state)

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

    def minimax_select(self, actions, game_state, start_time, time_limit=0.9):
        my_id = self.id
        opp_id = (my_id + 1) % 2
        best_action = None
        best_value = -math.inf

        for action in actions:
            if time.time() - start_time > time_limit:
                break
            try:
                sim_state = self.rule.generateSuccessor(deepcopy(game_state), action, my_id)
                opp_actions = self.rule.getLegalActions(sim_state, opp_id)
            except Exception:
                continue
            opp_actions = random.sample(opp_actions, min(5, len(opp_actions)))
            worst_case = math.inf
            for opp_action in opp_actions:
                if time.time() - start_time > time_limit:
                    break
                try:
                    opp_sim_state = self.rule.generateSuccessor(deepcopy(sim_state), opp_action, opp_id)
                    my_actions = self.rule.getLegalActions(opp_sim_state, my_id)
                    max_response = -math.inf
                    for my_response in my_actions:
                        if time.time() - start_time > time_limit:
                            break
                        try:
                            response_state = self.rule.generateSuccessor(deepcopy(opp_sim_state), my_response, my_id)
                            response_score = self.evaluate_action(my_response, response_state)
                            max_response = max(max_response, response_score)
                        except Exception:
                            continue
                    worst_case = min(worst_case, max_response)
                except Exception:
                    continue
            if worst_case > best_value:
                best_value = worst_case
                best_action = action

        return best_action

    def heuristic_select(self, actions, game_state):
        best_action = None
        best_score = -math.inf

        for action in actions:
            score = self.evaluate_action(action, game_state)
            if self.opponent_intent and action.get("coords") == self.opponent_intent:
                score += 15
            print(f"Evaluated action {action} → Score: {score}")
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
            score += self.count_forks(r, c, board, myc) * 10

            draft = action.get('draft_card')
            if draft:
                draft_positions = COORDS.get(draft, [])
                available = any(board[x][y] == EMPTY for x, y in draft_positions)
                if draft in ['jd', 'jc']:
                    score += 10
                elif draft in ['js', 'jh']:
                    score += 8
                elif available:
                    score += 5
                if draft == self.last_opponent_draft:
                    score += 3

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

    def count_forks(self, r, c, board, color):
        forks = 0
        directions = [(1,0), (0,1), (1,1), (1,-1)]
        for i in range(len(directions)):
            for j in range(i + 1, len(directions)):
                dr1, dc1 = directions[i]
                dr2, dc2 = directions[j]
                cnt1 = self.count_connected(r, c, dr1, dc1, board, color) + self.count_connected(r, c, -dr1, -dc1, board, color)
                cnt2 = self.count_connected(r, c, dr2, dc2, board, color) + self.count_connected(r, c, -dr2, -dc2, board, color)
                if cnt1 >= 2 and cnt2 >= 2:
                    forks += 1
        return forks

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
