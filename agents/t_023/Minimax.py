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
        # Track opponent action and draft
        opp_id = (self.id + 1) % 2
        opp_last = game_state.agents[opp_id].last_action
        if opp_last and 'coords' in opp_last:
            self.last_opponent_moves.append(opp_last['coords'])
            if len(self.last_opponent_moves) > 3:
                self.last_opponent_moves.pop(0)
            if opp_last.get('draft_card'):
                self.last_opponent_draft = opp_last['draft_card']

        # Infer threat
        self.opponent_intent = self.infer_opponent_goal(game_state)

        # Pre-order and trim root actions (beam search)
        scored = [(a, self.evaluate_action(a, game_state)) for a in actions]
        scored.sort(key=lambda x: x[1], reverse=True)
        root_actions = [a for a,_ in scored[:6]]  # beam width 6
        print(f"[Debug] Root: trimmed to {len(root_actions)} actions out of {len(actions)}")

        # Minimax
        start_time = time.time()
        time_limit = 0.9
        depth = 3
        best_action = None
        best_value = -math.inf
        for action in root_actions:
            # Timeout at root
            if time.time() - start_time > time_limit:
                print("[Debug] Root timeout, fallback to heuristic.")
                break

            next_state = self.simulate_action(game_state, action, self.id)
            # Skip no-op place/remove
            if action['type'] in ('place', 'remove') and next_state.board.chips == game_state.board.chips:
                continue

            value = self.minimax(next_state, depth-1, False, start_time, time_limit, -math.inf, math.inf)
            print(f"[Debug] Minimax eval action {action} -> {value}")

            # Timeout after eval
            if time.time() - start_time > time_limit:
                print("[Debug] Timeout during minimax eval, fallback.")
                break

            if value > best_value:
                best_value, best_action = value, action

        if best_action:
            print(f"[Debug] Minimax selected: {best_action} with value {best_value}")
            return best_action
        print("[Debug] Minimax failed or timed out, using heuristic.")
        return self.heuristic_select(actions, game_state)

    def minimax(self, state, depth, maximizing, start_time, time_limit, alpha, beta):
        # Cutoff
        if time.time() - start_time > time_limit or depth == 0:
            eval_val = self.evaluate_state(state, self.id if maximizing else (self.id+1)%self.rule.num_of_agent)
            print(f"[Debug] Leaf eval (depth {depth}) for {'max' if maximizing else 'min'} -> {eval_val}")
            return eval_val

        agent_id = self.id if maximizing else (self.id+1)%self.rule.num_of_agent
        legal = self.rule.getLegalActions(state, agent_id)
        print(f"[Debug] depth={depth} agent={agent_id} legal_actions={len(legal)}")

        # Order & trim
        scored = [(a, self.evaluate_action(a, state, is_opponent=(agent_id!=self.id))) for a in legal]
        scored.sort(key=lambda x: x[1], reverse=maximizing)
        acts = [a for a,_ in scored[:5]]  # beam width 5

        if maximizing:
            v = -math.inf
            for a in acts:
                ns = self.simulate_action(state, a, agent_id)
                if a['type'] in ('place','remove') and ns.board.chips == state.board.chips:
                    continue
                v = max(v, self.minimax(ns, depth-1, False, start_time, time_limit, alpha, beta))
                alpha = max(alpha, v)
                if beta <= alpha:
                    print(f"[Debug] Prune at max with alpha={alpha}, beta={beta}")
                    break
            return v
        else:
            v = math.inf
            for a in acts:
                ns = self.simulate_action(state, a, agent_id)
                if a['type'] in ('place','remove') and ns.board.chips == state.board.chips:
                    continue
                v = min(v, self.minimax(ns, depth-1, True, start_time, time_limit, alpha, beta))
                beta = min(beta, v)
                if beta <= alpha:
                    print(f"[Debug] Prune at min with alpha={alpha}, beta={beta}")
                    break
            return v

    def simulate_action(self, game_state, action, agent_id):
        try:
            return self.rule.generateSuccessor(deepcopy(game_state), action, agent_id)
        except Exception:
            return deepcopy(game_state)

    def infer_opponent_goal(self, game_state):
        board = game_state.board.chips
        # Draft-based single-spot threat
        if self.last_opponent_draft:
            spots = [p for p in COORDS.get(self.last_opponent_draft, []) if board[p[0]][p[1]] == EMPTY]
            if len(spots) == 1:
                print(f"[Debug] Draft threat at {spots[0]}")
                return spots[0]

        # Pattern-based threat
        if not self.last_opponent_moves:
            return None
        opp_id = (self.id+1) % self.rule.num_of_agent
        oc = game_state.agents[opp_id].colour
        pot = {}
        for r,c in self.last_opponent_moves:
            for dr,dc in [(1,0),(0,1),(1,1),(1,-1)]:
                for i in range(-4,1):
                    line = [(r+(i+j)*dr, c+(i+j)*dc) for j in range(5)]
                    if all(0 <= x < 10 and 0 <= y < 10 for x,y in line):
                        cnt = sum(1 for x,y in line if board[x][y] == oc)
                        emps = [(x,y) for x,y in line if board[x][y] == EMPTY]
                        if cnt >= 2 and emps:
                            for pos in emps:
                                pot[pos] = pot.get(pos,0) + cnt
        if pot:
            best = max(pot, key=pot.get)
            print(f"[Debug] Pattern threat at {best}")
            return best
        return None

    def evaluate_state(self, state, pid):
        acts = self.rule.getLegalActions(state, pid)
        best = -math.inf
        for a in acts:
            val = self.evaluate_action(a, state, is_opponent=(pid!=self.id))
            best = max(best, val)
        print(f"[Debug] evaluate_state for player {pid}: best {best} from {len(acts)} actions")
        return best if acts else 0

    def heuristic_select(self, actions, game_state):
        best, bs = None, -math.inf
        for a in actions:
            sc = self.evaluate_action(a, game_state)
            if sc > bs:
                bs, best = sc, a
        return best or random.choice(actions)

    def evaluate_action(self, action, game_state, is_opponent=False):
        board = game_state.board.chips
        pid = (self.id+1)%self.rule.num_of_agent if is_opponent else self.id
        col = game_state.agents[pid].colour
        typ = action['type']; coords = action.get('coords'); sc = 0
        center = [(4,4),(4,5),(5,4),(5,5)]
        if typ=='place' and coords:
            r,c = coords
            b2 = [row.copy() for row in board]
            b2[r][c] = col
            if sum(1 for x,y in center if b2[x][y]==col)==4:
                sc += 100
            seq,_ = self.rule.checkSeq(b2, game_state.agents[pid], (r,c))
            if seq:
                sc += 50 * seq['num_seq']
            sc += self.connected_score(r,c,board,col)
            sc += self.open_end_bonus(r,c,board,col)
            d = action.get('draft_card')
            if d in ['jd','jc']:
                sc += 8
            elif d in ['js','jh']:
                sc += 6
        elif typ=='remove' and coords:
            r,c = coords
            b2=[row.copy() for row in board]; b2[r][c]=EMPTY
            seq,_ = self.rule.checkSeq(b2, game_state.agents[(pid+1)%self.rule.num_of_agent],(r,c))
            sc += 40*seq['num_seq'] if seq else 5
        elif typ=='trade' and not is_opponent:
            hand = game_state.agents[pid].hand
            dead = [cd for cd in hand if all(board[x][y]!=EMPTY for x,y in COORDS.get(cd,[]))]
            sc += 10 if action.get('play_card') in dead else -2
        return sc

    def connected_score(self,r,c,board,color):
        tot = 0
        for dr,dc in [(1,0),(0,1),(1,1),(1,-1)]:
            f = self.count_connected(r,c,dr,dc,board,color)
            b = self.count_connected(r,c,-dr,-dc,board,color)
            tot += (1+f+b)**2
        return tot

    def open_end_bonus(self,r,c,board,color):
        bon=0
        for dr,dc in [(1,0),(0,1),(1,1),(1,-1)]:
            if self.check_empty(r,c,dr,dc,board) and self.check_empty(r,c,-dr,-dc,board):
                bon += 3
        return bon

    def count_connected(self,r,c,dr,dc,board,color):
        cnt = 0
        for i in range(1,5):
            nr, nc = r+dr*i, c+dc*i
            if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == color:
                cnt += 1
            else:
                break
        return cnt

    def check_empty(self,r,c,dr,dc,board):
        nr, nc = r+dr, c+dc
        return 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == EMPTY
