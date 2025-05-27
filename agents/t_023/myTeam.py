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
        self.eval_cache = {}          # transposition table cache
        self.killer_moves = {}        # depth -> [killer1, killer2]
        self.pv = {} 

    def _action_key(self, action):
        return (
            action.get('type'),
            action.get('play_card'),
            action.get('draft_card'),
            action.get('coords')
        )

    def _board_hash(self, state):
        # Simple hash of board chips layout
        return tuple(tuple(row) for row in state.board.chips)

    def SelectAction(self, actions, game_state):

        if sum(cell != EMPTY for row in game_state.board.chips for cell in row) <= 10:
            best_action = None
            best_score = float('-inf')
            for a in actions:
                score = self.evaluate_action(a, game_state)
                if score > best_score:
                    best_score = score
                    best_action = a
            return best_action


        turn_start = time.time()
        center_positions = {(4,4), (4,5), (5,4), (5,5)}
        # 0) Dead-card trades: find cards you can never play and trade them
        dead_cards = set()
        board = game_state.board.chips
        for a in actions:
            if a.get('type') == 'trade':
                play = a.get('play_card')
                if play not in ('jd','jc','jh','js'):
                    spots = COORDS.get(play, [])
                    if not any(board[r][c] == EMPTY for r, c in spots):
                        dead_cards.add(play)
        if dead_cards:
            best_trade, best_score = None, float('-inf')
            for a in actions:
                if a.get('type') == 'trade' and a.get('play_card') in dead_cards:
                    s = self.evaluate_action(a, game_state)
                    if s > best_score:
                        best_score, best_trade = s, a
            if best_trade:
                return best_trade
            
        # Immediate win/sequence
        for a in actions:
            if a.get('type') == 'place' and self.is_centre_win(game_state, a):
                return a
            elif a.get('type') == 'place' and self.is_sequence_move(game_state, a):
                return a

            elif a.get('type') == 'place' and a.get('coords') in center_positions:
                return a
        for a in actions:
            if a.get('type') == 'place':
                play = a.get('play_card', '')
                # two-eyed jack wild
                if play in ('jh','js') and a['coords'] in center_positions:
                    return a
                # existing centre/sequence logic…
                if self.is_centre_win(game_state, a):   return a
                if self.is_sequence_move(game_state, a): return a
                if a['coords'] in center_positions:      return a     
        
        best_remove, best_score = None, float('-inf')
        curr_threats = self._count_opponent_threats(game_state.board.chips,
                                                   game_state.agents[1-self.id].colour)
        curr_potential = self._count_opponent_potential_threats(game_state.board.chips,
                                                               game_state.agents[1-self.id].colour)
        for a in actions:
            if a.get('type') == 'remove':
                # simulate removal
                board_copy = [row.copy() for row in game_state.board.chips]
                r, c = a['coords']
                board_copy[r][c] = EMPTY
                after_threats = self._count_opponent_threats(board_copy,
                                           game_state.agents[1-self.id].colour)
                after_potential = self._count_opponent_potential_threats(board_copy,
                                           game_state.agents[1-self.id].colour)
                blocked_immediate = curr_threats - after_threats
                blocked_potential = curr_potential - after_potential
                score = blocked_immediate * 10 + blocked_potential
                if score > best_score:
                    best_score, best_remove = score, a
        if best_remove:
            return best_remove
        
        # Heuristic caching
        self.heuristic_scores.clear()
        best_h_action, best_h_score = None, float('-inf')
        for a in actions:
            self.apply_action(game_state, a, self.id)
            h = self.evaluate_action(a, game_state)
            self.undo_action(game_state, a, self.id)
            self.heuristic_scores[self._action_key(a)] = h
            if h > best_h_score:
                best_h_score, best_h_action = h, a
        # Time and depth
        elapsed = time.time() - turn_start
        remaining = self.TIME_LIMIT - elapsed
        if remaining < 0.1:
            return best_h_action
        if remaining > 0.6 * self.TIME_LIMIT:
            max_depth = 4
        elif remaining > 0.3 * self.TIME_LIMIT:
            max_depth = 3
        else:
            max_depth = 2
        # Iterative deepening
        best_move = best_h_action
        for d in range(1, max_depth+1):
            if time.time() - turn_start > self.TIME_LIMIT - 0.05:
                break
            self.start_time = turn_start
            mv = self._timed_minimax(game_state, d)
            if mv:
                best_move = mv
                self.pv[d] = mv
        return best_move
    
    def blocks_opponent_threat(self, game_state, action):
        # count how many open-ended opponent sequences of length 4 exist right now
        before = self._count_opponent_threats(game_state.board.chips,
                                            game_state.agents[1-self.id].colour)
        # simulate the removal
        board_copy = [row.copy() for row in game_state.board.chips]
        r, c = action['coords']
        if action.get('type') == 'place':
            board_copy[r][c] = game_state.agents[self.id].colour
        elif action.get('type') == 'remove':
            board_copy[r][c] = EMPTY

        after = self._count_opponent_threats(board_copy,
                                            game_state.agents[1-self.id].colour)
        
        # if we knocked out at least one threat, this removal is critical
        return after < before
    
    def _count_opponent_potential_threats(self, board, opp_colour):
        """Count windows where opponent has 3 chips and 2 empties (potential threats)."""
        threats = 0
        directions = [(1,0), (0,1), (1,1), (1,-1)]
        N = 10
        for dr, dc in directions:
            for r in range(N):
                for c in range(N):
                    window = [(r + dr*i, c + dc*i) for i in range(5)]
                    if any(not (0 <= x < N and 0 <= y < N) for x,y in window):
                        continue
                    vals = [board[x][y] for x,y in window]
                    if vals.count(opp_colour) == 3 and vals.count(EMPTY) == 2:
                        threats += 1
        return threats
    
    def is_centre_win(self, game_state, action):
        board = [row.copy() for row in game_state.board.chips]
        r, c = action.get('coords', (None, None))
        if r is None: return False
        board[r][c] = game_state.agents[self.id].colour
        centers = [(4,4),(4,5),(5,4),(5,5)]
        return all(board[x][y] == game_state.agents[self.id].colour for x,y in centers)

    def is_sequence_move(self, game_state, action):
        if action.get('type') != 'place' or 'coords' not in action:
            return False
        # coords and colour
        r, c = action['coords']
        colour = game_state.agents[self.id].colour

        # 1) Copy the board and simulate the placement
        board_copy = [row.copy() for row in game_state.board.chips]
        board_copy[r][c] = colour

        # 2) Ask the SAME GameRule you use elsewhere
        seq_info, _ = self.rule.checkSeq(board_copy,
                                         game_state.agents[self.id],
                                         (r, c))

        # 3) Return True only if it actually forms 1+ sequences
        return bool(seq_info and seq_info.get('num_seq', 0) > 0)

    def ensure_opponent_hand(self, state, opp_id):
        agent = state.agents[opp_id]
        cur_draft = list(state.board.draft)
        # If we've already initialized the opponent's hand, update it based on draft changes
        if hasattr(agent, 'hand') and agent.hand is not None:
            if hasattr(self, 'prev_draft') and self.prev_draft is not None:
                prev_set = set(self.prev_draft)
                curr_set = set(cur_draft)
                picked = list(prev_set - curr_set)
                if picked:
                    # Opponent picked this card from draft
                    agent.hand.append(picked[0])
            # store current draft for next comparison
            self.prev_draft = cur_draft.copy()
            return
        # First-time initialization: approximate opponent hand
        full_deck = [r + s for r in '23456789tjqka' for s in 'dchs']
        used = [v for row in state.board.chips for v in row if v and v != 'jk']
        used += state.deck.discards + cur_draft
        remaining = [c for c in full_deck if c not in used]
        if len(remaining) < 6:
            remaining += cur_draft
        agent.hand = random.sample(remaining, min(6, len(remaining)))
        # initialize prev_draft
        self.prev_draft = cur_draft.copy()

    def _timed_minimax(self, root, depth):
        def max_value(state, d, alpha, beta):
            if time.time()-self.start_time>self.TIME_LIMIT or d==0 or self.rule.gameEnds():
                return self._eval_state(state)
            v = float('-inf')
            children = self.rule.getLegalActions(state,self.id)
            # PV and killer ordering
            if d in self.killer_moves:
                for km in self.killer_moves[d]:
                    if km in children:
                        children.remove(km)
                        children.insert(0,km)
            if d-1 in self.pv:
                pv_move = self.pv[d-1]
                if pv_move in children:
                    children.remove(pv_move)
                    children.insert(0,pv_move)
            children.sort(key=lambda a:self.heuristic_scores.get(self._action_key(a),0),reverse=True)
            for a in children:
                if time.time()-self.start_time>self.TIME_LIMIT: break
                self.apply_action(state,a,self.id)
                t = min_value(state,d-1,alpha,beta)
                self.undo_action(state,a,self.id)
                if t>v: v,t=v,t
                alpha = max(alpha,v)
                if alpha>=beta:
                    # record killer
                    self.killer_moves.setdefault(d,[])
                    if a not in self.killer_moves[d]:
                        self.killer_moves[d].append(a)
                        if len(self.killer_moves[d])>2:
                            self.killer_moves[d].pop(0)
                    break
            return v

        def min_value(state, d, alpha, beta):
            if time.time()-self.start_time>self.TIME_LIMIT or d==0 or self.rule.gameEnds():
                return self._eval_state(state)
            v = float('inf')
            opp = 1-self.id
            self.ensure_opponent_hand(state,opp)
            children = self.rule.getLegalActions(state,opp)
            if d in self.killer_moves:
                for km in self.killer_moves[d]:
                    if km in children:
                        children.remove(km)
                        children.insert(0,km)
            children.sort(key=lambda a:self.heuristic_scores.get(self._action_key(a),0))
            for a in children:
                if time.time()-self.start_time>self.TIME_LIMIT: break
                self.apply_action(state,a,opp)
                t = max_value(state,d-1,alpha,beta)
                self.undo_action(state,a,opp)
                if t<v: v,t=v,t
                beta = min(beta,v)
                if beta<=alpha:
                    self.killer_moves.setdefault(d,[])
                    if a not in self.killer_moves[d]:
                        self.killer_moves[d].append(a)
                        if len(self.killer_moves[d])>2:
                            self.killer_moves[d].pop(0)
                    break
            return v

        best_act,best_score = None,float('-inf')
        children = self.rule.getLegalActions(root,self.id)
        # PV/killer/root ordering
        if 0 in self.pv and self.pv[0] in children:
            children.remove(self.pv[0]); children.insert(0,self.pv[0])
        for km in self.killer_moves.get(depth,[]):
            if km in children:
                children.remove(km); children.insert(0,km)
        children.sort(key=lambda a:self.heuristic_scores.get(self._action_key(a),0),reverse=True)
        for a in children:
            if time.time()-self.start_time>self.TIME_LIMIT: break
            self.apply_action(root,a,self.id)
            s = min_value(root,depth-1,float('-inf'),float('inf'))
            self.undo_action(root,a,self.id)
            if s>best_score:
                best_score,best_act=s,a
        return best_act
    
    def _eval_state(self,state):
        h = self._board_hash(state)
        if h in self.eval_cache: return self.eval_cache[h]
        board = state.board.chips
        my,opp = state.agents[self.id],state.agents[1-self.id]
        seq_score = (my.completed_seqs-opp.completed_seqs)*500
        best_h = max(self.heuristic_scores.get(self._action_key(a),self.evaluate_action(a,state))
                     for a in self.rule.getLegalActions(state,self.id))
        centers = [(4,4),(4,5),(5,4),(5,5)]
        center_diff = sum(board[r][c]==my.colour for r,c in centers)- \
                      sum(board[r][c]==opp.colour for r,c in centers)
        center_score = center_diff*800
        opp_colour    = state.agents[1-self.id].colour
        opp_threats   = self._count_opponent_threats(state.board.chips, opp_colour)
        threat_score  = -opp_threats * 200
        total = seq_score+best_h+center_score+threat_score
        self.eval_cache[h]=total
        return total

    def _count_opponent_threats(self, board, opp_colour):
        threats = 0
        directions = [(1,0), (0,1), (1,1), (1,-1)]
        N = 10
        for dr, dc in directions:
            # for each cell as a potential start of a 5-long window
            for r in range(N):
                for c in range(N):
                    # build the five positions
                    seq = [(r + dr*i, c + dc*i) for i in range(5)]
                    # check that all are on-board
                    if any(not (0 <= x < N and 0 <= y < N) for x,y in seq):
                        continue
                    vals = [board[x][y] for x,y in seq]
                    if vals.count(opp_colour) == 4 and vals.count(EMPTY) == 1:
                        threats += 1
        return threats
    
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
                if held >= 3:
                    score += 800
                elif held == 2:
                    score += 500
                elif held == 1:
                    score += 200
            dist = min(abs(r - cx) + abs(c - cy) for cx, cy in center)
            K    = 5  # you can tune this up or down
            proximity_bonus = max(0, K - dist)
            score += proximity_bonus

            pot = self.count_potential_sequence(r, c, board, myc)
            score += pot * 5 if pot >= 3 else pot * 2

            score += self.two_sided_score(r, c, board, myc) *2
            score += self.count_forks(r, c, board, myc) *4
            score += self.opponent_block_score(r, c, board, opc) *8

            # -- cluster bonus: favor crowding near own chips --
            cluster = 0
            for dr in (-1,0,1):
                for dc in (-1,0,1):
                    if dr==0 and dc==0: continue
                    nr, nc = r+dr, c+dc
                    if 0<=nr<10 and 0<=nc<10 and board[nr][nc] == myc:
                        cluster += 1
            score += cluster * 3

            # -- growing frontier count: favor expanding cluster frontier --
            frontier = set()
            # include this new chip in frontier calc
            chips_coords = [(i,j) for i in range(10) for j in range(10) if board[i][j]==myc] + [(r,c)]
            for (pr, pc) in chips_coords:
                for dr, dc in [(1,0),(0,1),( -1,0),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]:
                    nr, nc = pr+dr, pc+dc
                    if 0<=nr<10 and 0<=nc<10 and board[nr][nc]==EMPTY:
                        frontier.add((nr,nc))
            score += len(frontier) * 2

        elif typ == 'remove' and coords:
            r, c = coords
            score += self.evaluate_remove(r, c, board, opc) *5
        elif typ == 'trade':
            play = action.get('play_card')
            draft = action.get('draft_card')

            # Jack priority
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
                    max_pot += cnt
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
                val += cnt * 10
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
