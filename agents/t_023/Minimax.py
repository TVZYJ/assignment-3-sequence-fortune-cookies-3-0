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
        self.TIME_LIMIT = 0.9
        self.heuristic_scores = {}

    def _action_key(self, action):
        return (
            action.get('type'),
            action.get('play_card'),
            action.get('draft_card'),
            action.get('coords')
        )

    def SelectAction(self, actions, game_state):
        print(f"[Agent {self.id}] === New SelectAction ===")
        turn_start = time.time()
        for a in actions:
            # Immediate center-win check
            if a.get('type') == 'place' and self.is_centre_win(game_state, a):
                return a
            # Check if have an action that can directly form a sequence
            if a['type'] == 'place' and self.is_sequence_move(game_state, a):
                return a

        # 1) Heuristic evaluation and caching
        print(f"[Agent {self.id}] Computing heuristic scores...")
        self.heuristic_scores.clear()
        best_h_score = float('-inf')
        best_h_action = None
        for a in actions:
            self.apply_action(game_state, a, self.id)
            h_score = self.evaluate_action(a, game_state)
            self.undo_action(game_state, a, self.id)
            key = self._action_key(a)
            self.heuristic_scores[key] = h_score
            print(f"[Agent {self.id}]   Heuristic {a} -> {h_score:.2f}")
            if h_score > best_h_score:
                best_h_score, best_h_action = h_score, a
        print(f"[Agent {self.id}] Heuristic best: {best_h_action} ({best_h_score:.2f})")

        # 2) Check remaining time for minimax guard
        elapsed = time.time() - turn_start
        remaining = self.TIME_LIMIT - elapsed
        print(f"[Agent {self.id}] Time after heuristic: {remaining:.3f}s (elapsed {elapsed:.3f}s)")
        if remaining <= 0.1:
            print(f"[Agent {self.id}] Not enough time for minimax, fallback heuristic: {best_h_action}")
            return best_h_action

        # 3) Dynamic minimax depth based on remaining time
        depth = 1
        if remaining > 0.6 * self.TIME_LIMIT:
            depth = 3
        elif remaining > 0.3 * self.TIME_LIMIT:
            depth = 2
        print(f"[Agent {self.id}] Running minimax with depth={depth}")

        # 4) Minimax with alpha-beta and time check
        self.start_time = turn_start
        action = self._timed_minimax(game_state, depth)

        # 5) Choose final action
        if action:
            print(f"[Agent {self.id}] Minimax selected: {action}")
            return action
        else:
            print(f"[Agent {self.id}] Minimax timed out, fallback heuristic: {best_h_action}")
            return best_h_action
    
    def is_centre_win(self, game_state, action):
        # Simulate placement to check control of all four center positions
        board = [row.copy() for row in game_state.board.chips]
        r, c = action.get('coords', (None, None))
        if r is None: return False
        board[r][c] = game_state.agents[self.id].colour
        centers = [(4,4), (4,5), (5,4), (5,5)]
        for x, y in centers:
            if board[x][y] != game_state.agents[self.id].colour:
                return False
        return True
    
    def is_sequence_move(self, game_state, action):
        """
        Use checkSeq to detect if placing at coords creates a new sequence immediately.
        """
        # Only 'place' actions can form a sequence
        if action.get('type') != 'place' or 'coords' not in action:
            return False
        # Prepare board and player state
        board = game_state.board.chips
        plr_state = game_state.agents[self.id]
        # Instantiate rule engine and check for new sequence
        rule = GameRule(2)
        seq_info, _ = rule.checkSeq(board, plr_state, action['coords'])
        return seq_info is not None and seq_info.get('num_seq', 0) > 0
    
    def ensure_opponent_hand(self, state, opponent_id):
        agent = state.agents[opponent_id]
        if not hasattr(agent, 'hand') or agent.hand is None:
            full_deck = [r + s for r in '23456789tjqka' for s in 'dchs']
            used = []
            for r in range(10):
                for c in range(10):
                    v = state.board.chips[r][c]
                    if v and v != 'jk': used.append(v)
            used += state.deck.discards + state.board.draft
            remaining = [card for card in full_deck if card not in used]
            if len(remaining) < 6:
                remaining += state.board.draft
            import random
            agent.hand = random.sample(remaining, min(6, len(remaining)))

    def _timed_minimax(self, root_state, depth):
        print(f"[Agent {self.id}] Enter _timed_minimax depth={depth}")
        calls = {'max':0, 'min':0}

        def max_value(state, d, alpha, beta):
            calls['max'] += 1
            elapsed = time.time() - self.start_time
            print(f"[Agent {self.id}] max_value#{calls['max']} d={d} a={alpha:.2f} b={beta:.2f} e={elapsed:.3f}")
            if elapsed > self.TIME_LIMIT or d == 0 or self.rule.gameEnds():
                val = self._eval_state(state)
                print(f"[Agent {self.id}]   leaf/max val={val:.2f}")
                return val
            v = float('-inf')
            for a in self.rule.getLegalActions(state, self.id):
                # break if time exhausted
                if time.time() - self.start_time > self.TIME_LIMIT:
                    val = self._eval_state(state)
                    print(f"[Agent {self.id}]   max_value loop timeout, breaking")
                    return val
                self.apply_action(state, a, self.id)
                v = max(v, min_value(state, d-1, alpha, beta))
                self.undo_action(state, a, self.id)
                alpha = max(alpha, v)
                if beta <= alpha:
                    print(f"[Agent {self.id}]   max prune v={v:.2f}")
                    break
            return v

        def min_value(state, d, alpha, beta):
            calls['min'] += 1
            elapsed = time.time() - self.start_time
            print(f"[Agent {self.id}] min_value#{calls['min']} d={d} a={alpha:.2f} b={beta:.2f} e={elapsed:.3f}")
            if elapsed > self.TIME_LIMIT or d == 0 or self.rule.gameEnds():
                val = self._eval_state(state)
                print(f"[Agent {self.id}]   leaf/min val={val:.2f}")
                return val
            v = float('inf')
            opp = 1 - self.id
            self.ensure_opponent_hand(state, opp)
            for a in self.rule.getLegalActions(state, opp):
                # break if time exhausted
                if time.time() - self.start_time > self.TIME_LIMIT:
                    val = self._eval_state(state)
                    print(f"[Agent {self.id}]   min_value loop timeout, breaking")
                    return val
                self.apply_action(state, a, opp)
                v = min(v, max_value(state, d-1, alpha, beta))
                self.undo_action(state, a, opp)
                beta = min(beta, v)
                if beta <= alpha:
                    print(f"[Agent {self.id}]   min prune v={v:.2f}")
                    break
            return v

        best_act = None
        best_score = float('-inf')
        legal = self.rule.getLegalActions(root_state, self.id)
        print(f"[Agent {self.id}] root actions={len(legal)}")
        for idx, a in enumerate(legal,1):
            if time.time() - self.start_time > self.TIME_LIMIT:
                print(f"[Agent {self.id}] timeout at root#{idx}")
                break
            print(f"[Agent {self.id}] root#{idx} {a}")
            self.apply_action(root_state, a, self.id)
            score = min_value(root_state, depth-1, float('-inf'), float('inf'))
            self.undo_action(root_state, a, self.id)
            print(f"[Agent {self.id}] eval {a} -> {score:.2f}")
            if score > best_score:
                best_score, best_act = score, a
        print(f"[Agent {self.id}] exit minimax best={best_act} score={best_score:.2f}\n")
        return best_act


    def _eval_state(self, state):
        board = state.board.chips
        my = state.agents[self.id]
        opp = state.agents[1-self.id]
        # 1) Sequence difference
        seq_score = (my.completed_seqs - opp.completed_seqs) * 1000
        # 2) Best personal move potential
        best_h = max(
            self.heuristic_scores.get(self._action_key(a), self.evaluate_action(a, state))
            for a in self.rule.getLegalActions(state, self.id)
        )
        # 3) Center control difference
        centers = [(4,4),(4,5),(5,4),(5,5)]
        center_diff = sum(board[r][c]==my.colour for r,c in centers) - \
                      sum(board[r][c]==opp.colour for r,c in centers)
        # 4) Opponent threat potential
        opp_best_h = max(
            self.heuristic_scores.get(self._action_key(a), self.evaluate_action(a, state))
            for a in self.rule.getLegalActions(state, 1-self.id)
        )
        # 5) Fork threat difference
        key_pts = centers + [(0,0),(0,9),(9,0),(9,9)]
        my_forks  = sum(self.count_forks(r,c,board,my.colour) for r,c in key_pts)
        opp_forks = sum(self.count_forks(r,c,board,opp.colour) for r,c in key_pts)
        fork_diff = my_forks - opp_forks
 
        # Combined evaluation
        total = (seq_score
                 + best_h
                 + 500 * center_diff
                 - opp_best_h
                 + 20 * fork_diff
                 )
        print(f"[Agent {self.id}] _eval_state seq={seq_score} h={best_h:.2f} center={center_diff} "
              f"opp_h={opp_best_h:.2f} forks={fork_diff}  total={total:.2f}")
        return total

    def evaluate_action(self, action, game_state):
        board = game_state.board.chips
        myc = game_state.agents[self.id].colour
        opc = game_state.agents[(self.id+1)%2].colour
        typ = action.get('type')
        coords = action.get('coords')
        chips3 = [row.copy() for row in board]
        score = 0
        center = [(4,4),(4,5),(5,4),(5,5)]
        if typ == 'place' and coords:
            r, c = coords
            chips3[r][c] = myc
            if (r, c) in center:
                held = sum(1 for x, y in center if chips3[x][y] == myc)
                score += 50 if held >= 3 else 20

            pot = self.count_potential_sequence(r, c, board, myc)
            score += pot * 5 if pot >= 3 else pot * 2

            score += self.two_sided_score(r, c, board, myc) *2
            score += self.count_forks(r, c, board, myc) *4
            score += self.opponent_block_score(r, c, board, opc) *8
        elif typ == 'remove' and coords:
            r, c = coords
            score += self.evaluate_remove(r, c, board, opc) *5
        elif typ == 'trade':
            # Jack priority
            draft = action.get('draft_card')
            if draft in ['jd', 'jc']:
                score += 100
            elif draft in ['jh', 'js']:
                score += 90
            # Evaluate based on hypothetical placement of draft
            positions = COORDS.get(draft, [])
            trade_score = -float('inf')
            for (r, c) in positions:
                if board[r][c] == EMPTY:
                    pot = self.count_potential_sequence(r, c, board, myc) * 2
                    conn = self.two_sided_score(r, c, board, myc)
                    forks = self.count_forks(r, c, board, myc)
                    block = self.opponent_block_score(r, c, board, opc)
                    s = pot + conn + forks + block
                    trade_score = max(trade_score, s)
            score += trade_score if trade_score != -float('inf') else -3
        print(f"[Agent {self.id}] evaluate_action {action} -> {score:.2f}")
        return score

    def apply_action(self, state, action, agent_id):
        agent = state.agents[agent_id]
        board = state.board.chips
        if action['type'] == 'trade':
            return
        r, c = action['coords']
        if action['type'] == 'place':
            board[r][c] = agent.colour
        elif action['type'] == 'remove':
            board[r][c] = EMPTY

    def undo_action(self, state, action, agent_id):
        agent = state.agents[agent_id]
        board = state.board.chips
        if action['type'] == 'trade':
            return
        r, c = action['coords']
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
                    if not (0 <= nr < 10 and 0 <= nc < 10): cnt = -1; break
                    v = board[nr][nc]
                    if (nr, nc) == (r, c) or v == colour:
                        cnt += 1
                    elif v == EMPTY:
                        gaps += 1
                    else:
                        cnt = -1; break
                if cnt >= 3 and gaps <= 2 and cnt > max_pot:
                    max_pot = cnt
        return max_pot

    def two_sided_score(self, r, c, board, colour):
        total = 0
        for dr, dc in [(1,0),(0,1),(1,1),(1,-1)]:
            f = self.count_connected(r, c, dr, dc, board, colour)
            b = self.count_connected(r, c, -dr, -dc, board, colour)
            total += (f + b + 1) * 2
            for nr, nc in [(r+dr*(f+1), c+dc*(f+1)), (r-dr*(b+1), c-dc*(b+1))]:
                if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == EMPTY:
                    total += 1
        return total

    def count_forks(self, r, c, board, colour):
        forks = 0
        dirs = [(1,0),(0,1),(1,1),(1,-1)]
        for i in range(len(dirs)):
            for j in range(i+1, len(dirs)):
                dr1, dc1 = dirs[i]
                dr2, dc2 = dirs[j]
                cnt1 = (self.count_connected(r, c, dr1, dc1, board, colour) +
                        self.count_connected(r, c, -dr1, -dc1, board, colour))
                cnt2 = (self.count_connected(r, c, dr2, dc2, board, colour) +
                        self.count_connected(r, c, -dr2, -dc2, board, colour))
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
            cnt = (self.count_connected(r, c, dr, dc, board, opc) +
                   self.count_connected(r, c, -dr, -dc, board, opc))
            if cnt >= 3:
                val += cnt * 8
            elif cnt == 2:
                val += cnt * 5
        return val

    def count_connected(self, r, c, dr, dc, board, colour):
        cnt = 0
        for i in range(1,5):
            nr, nc = r + dr*i, c + dc*i
            if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == colour:
                cnt += 1
            else:
                break
        return cnt
