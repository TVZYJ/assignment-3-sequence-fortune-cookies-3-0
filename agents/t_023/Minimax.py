from template import Agent
import random
import time
from Sequence.sequence_model import SequenceGameRule as GameRule
from Sequence.sequence_utils import EMPTY

TIME_LIMIT = 0.95

class myAgent(Agent):
    def __init__(self, _id):
        super().__init__(_id)
        self.id = _id
        self.rule = GameRule(2)

    def SelectAction(self, actions, game_state):
        self.start_time = time.time()
        depth_limit = 2

        best_action = self.heuristic_action(actions, game_state)
        
        # Try minimax
        print(f"[Agent {self.id}] Calling minimax_decision (depth={depth_limit})...")
        action = self.minimax_decision(game_state, depth_limit)
        if action is not None:
            best_action = action
            print(f"[Agent {self.id}] Minimax selected action: {best_action}")
        else:
            elapsed = time.time() - self.start_time
            print(f"[Agent {self.id}] Minimax returned None after {elapsed:.3f}s → using fallback heuristic")
        return best_action

    def minimax_decision(self, root_state, depth):
        def max_value(state, depth, alpha, beta):
            if depth == 0 or self.is_terminal(state):
                return self.evaluate(state)

            max_eval = float("-inf")
            actions = self.rule.getLegalActions(state, self.id)
            for action in actions:
                if time.time() - self.start_time > TIME_LIMIT:
                    break
                self.apply_action(state, action, self.id)
                eval_score = min_value(state, depth-1, alpha, beta)
                self.undo_action(state, action, self.id)
                max_eval = max(max_eval, eval_score)
                alpha = max(alpha, eval_score)
                if beta <= alpha:
                    break
            return max_eval

        def min_value(state, depth, alpha, beta):
            if depth == 0 or self.is_terminal(state):
                
                return self.evaluate(state)

            min_eval = float("inf")
            opponent_id = 1 - self.id
            self.ensure_opponent_hand(state, opponent_id)
            actions = self.rule.getLegalActions(state, opponent_id)

            for action in actions:
                if time.time() - self.start_time > TIME_LIMIT:
                    break
                self.apply_action(state, action, opponent_id)
                eval_score = max_value(state, depth-1, alpha, beta)
                self.undo_action(state, action, opponent_id)
                min_eval = min(min_eval, eval_score)
                beta = min(beta, eval_score)
                if beta <= alpha:
                    break
            return min_eval

        best_action = None
        best_score = float("-inf")
        actions = self.rule.getLegalActions(root_state, self.id)

        for action in actions:
            if time.time() - self.start_time > TIME_LIMIT:
                print(f"[Agent {self.id}] minimax loop: time limit reached before evaluating action {action}")
                
                break
            self.apply_action(root_state, action, self.id)
            score = max_value(root_state, depth-1, float("-inf"), float("inf"))
            self.undo_action(root_state, action, self.id)
            print(f"[Agent {self.id}]   action {action} → score {score}")
            if score > best_score:
                best_score = score
                best_action = action
        print(f"[Agent {self.id}] ↳ Exiting minimax_decision, best_score={best_score}")
        
        return best_action

    def apply_action(self, state, action, agent_id):
        agent = state.agents[agent_id]
        board = state.board.chips

        if action['type'] == 'trade':
            return

        r, c = action['coords']

        if action['type'] == 'place':
            board[r][c] = agent.colour
        elif action['type'] == 'remove':
            board[r][c] = '  '  # EMPTY

    def undo_action(self, state, action, agent_id):
        agent = state.agents[agent_id]
        board = state.board.chips

        if action['type'] == 'trade':
            return

        r, c = action['coords']

        if action['type'] == 'place':
            board[r][c] = '  '
        elif action['type'] == 'remove':
            board[r][c] = agent.opp_colour

    def is_terminal(self, state):
        return self.rule.gameEnds()

    def evaluate_state(self, state):
        # Base: difference in completed sequences
        me = state.agents[self.id].completed_seqs
        opp = state.agents[1 - self.id].completed_seqs
        seq_score = (me - opp) * 1000
        

    def ensure_opponent_hand(self, state, opponent_id):
        agent = state.agents[opponent_id]

        if not hasattr(agent, 'hand') or agent.hand is None:
            full_deck = ['2d','3d','4d','5d','6d','7d','8d','9d','td','jd','qd','kd','ad',
                         '2c','3c','4c','5c','6c','7c','8c','9c','tc','jc','qc','kc','ac',
                         '2h','3h','4h','5h','6h','7h','8h','9h','th','jh','qh','kh','ah',
                         '2s','3s','4s','5s','6s','7s','8s','9s','ts','js','qs','ks','as']

            used_cards = []
            board = state.board.chips
            for r in range(10):
                for c in range(10):
                    if board[r][c] != '  ' and board[r][c] != 'jk':
                       
                        used_cards.append(board[r][c])

            used_cards += state.deck.discards  

            
            used_cards += state.board.draft

            remaining_cards = [card for card in full_deck if card not in used_cards]

            if len(remaining_cards) < 6:
                remaining_cards += state.board.draft

            agent.hand = random.sample(remaining_cards, min(6, len(remaining_cards)))
    
    def heuristic_action(self, actions, state):
        best_score = float('-inf')
        best_action = None
        for a in actions:
            self.apply_action(state, a, self.id)
            score = self.evaluate_action(a, state)
            self.undo_action(state, a, self.id)
            if score > best_score:
                best_score, best_action = score, a
        return best_action or random.choice(actions)
    
    def evaluate_action(self, action, game_state):
        board = game_state.board.chips
        myc = game_state.agents[self.id].colour
        opc = game_state.agents[(self.id + 1) % 2].colour
        typ = action.get('type')
        coords = action.get('coords')
        chips3 = [row.copy() for row in board]
        score = 0
        center = [(4,4),(4,5),(5,4),(5,5)]

        if typ == 'place' and coords:
            r, c = coords
            chips3[r][c] = myc

            # central control bonus
            if (r, c) in center:
                held = sum(1 for x, y in center if chips3[x][y] == myc)
                score += 20 if held >= 3 else 8

            # potential sequence
            pot = self.count_potential_sequence(r, c, board, myc)
            score += pot * 3 if pot >= 3 else pot * 2

            # connectivity and forks
            score += self.two_sided_score(r, c, board, myc) * 2
            score += self.count_forks(r, c, board, myc) * 4

            # block opponent
            score += self.opponent_block_score(r, c, board, opc) * 8

        elif typ == 'remove' and coords:
            r, c = coords
            score += self.evaluate_remove(r, c, board, opc) * 5

        elif typ == 'trade':
            score -= 3

        return score
    
    def apply_action(self, state, action, agent_id):
        agent = state.agents[agent_id]
        board = state.board.chips
        if action['type'] == 'trade':
            return
        r, c = action.get('coords', (None, None))
        if action['type'] == 'place':
            board[r][c] = agent.colour
        elif action['type'] == 'remove':
            board[r][c] = EMPTY

    def undo_action(self, state, action, agent_id):
        agent = state.agents[agent_id]
        board = state.board.chips
        if action['type'] == 'trade':
            return
        r, c = action.get('coords', (None, None))
        if action['type'] == 'place':
            board[r][c] = EMPTY
        elif action['type'] == 'remove':
            board[r][c] = agent.opp_colour
    
    def count_potential_sequence(self, r, c, board, colour):
        max_pot = 0
        for dr, dc in [(1,0),(0,1),(1,1),(1,-1)]:
            for off in range(-4,1):
                cnt, gaps = 0, 0
                for i in range(5):
                    nr, nc = r + dr*(off+i), c + dc*(off+i)
                    if not (0 <= nr < 10 and 0 <= nc < 10):
                        cnt = -1
                        break
                    v = board[nr][nc]
                    if (nr, nc) == (r, c) or v == colour:
                        cnt += 1
                    elif v == EMPTY:
                        gaps += 1
                    else:
                        cnt = -1
                        break
                if cnt >= 3 and gaps <= 2:
                    max_pot = max(max_pot, cnt)
        return max_pot

    def two_sided_score(self, r, c, board, colour):
        total = 0
        for dr, dc in [(1,0),(0,1),(1,1),(1,-1)]:
            f = self.count_connected(r, c, dr, dc, board, colour)
            b = self.count_connected(r, c, -dr, -dc, board, colour)
            length = f + b + 1
            total += length * 2
            # open ends
            for nr, nc in [(r+dr*(f+1), c+dc*(f+1)), (r-dr*(b+1), c-dc*(b+1))]:
                if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == EMPTY:
                    total += 1
        return total

    def count_forks(self, r, c, board, colour):
        forks = 0
        for dr1, dc1 in [(1,0),(0,1),(1,1),(1,-1)]:
            for dr2, dc2 in [(1,0),(0,1),(1,1),(1,-1)]:
                if (dr1, dc1) >= (dr2, dc2):
                    continue
                cnt1 = self.count_connected(r, c, dr1, dc1, board, colour) + self.count_connected(r, c, -dr1, -dc1, board, colour)
                cnt2 = self.count_connected(r, c, dr2, dc2, board, colour) + self.count_connected(r, c, -dr2, -dc2, board, colour)
                if cnt1 >= 3 and cnt2 >= 3:
                    forks += 3
                elif cnt1 >= 2 and cnt2 >= 2:
                    forks += 1
        return forks

    def opponent_block_score(self, r, c, board, opc):
        score = 0
        for dr, dc in [(1,0),(0,1),(1,1),(1,-1)]:
            for off in range(-4,1):
                seq = [(r+dr*(off+i), c+dc*(off+i)) for i in range(5)]
                if all(0 <= x < 10 and 0 <= y < 10 for x, y in seq):
                    vals = [board[x][y] for x, y in seq]
                    if vals.count(opc) == 4 and vals.count(EMPTY) == 1:
                        score += 1
        return score

    def evaluate_remove(self, r, c, board, opc):
        val = 0
        for dr, dc in [(1,0),(0,1),(1,1),(1,-1)]:
            count = self.count_connected(r, c, dr, dc, board, opc) + self.count_connected(r, c, -dr, -dc, board, opc)
            if count >= 3:
                val += count * 8
            elif count == 2:
                val += count * 5
        return val

    def count_connected(self, r, c, dr, dc, board, colour):
        cnt = 0
        for i in range(1,5):
            nr, nc = r + dr*i, c + dc*i
            if not (0 <= nr < 10 and 0 <= nc < 10) or board[nr][nc] != colour:
                break
            cnt += 1
        return cnt