from template import Agent
from Sequence.sequence_model import SequenceGameRule
from Sequence.sequence_model import SequenceState
from Sequence.sequence_utils import EMPTY
from Sequence.sequence_model import COORDS
import random
import time
import copy

heart_coords = [(4, 4), (4, 5), (5, 4), (5, 5)]
corner_coords = [(0, 0), (0, 9), (9, 0), (9, 9)]

class myAgent(Agent):
    def __init__(self, _id):
        super().__init__(_id)
        self.id = _id
        self.rule = SequenceGameRule(2)
        self.max_time = 0.9

    def heuristic(self, game_state, action):
        plr_state = game_state.agents[self.id]
        board = game_state.board.chips
        my_color = plr_state.colour
        opp_color = plr_state.opp_colour

        score = 0

        if action["type"] == "place" and action["coords"] is not None:
            r, c = action["coords"]

            # handle two-eyed Jack (jc, jd)
            play_card = action.get("play_card")
            if play_card in ['jd', 'jc']:
                if (r, c) in heart_coords:
                    return 950
                opp_threat = self._block_opponent_potential_line_score(board, r, c, opp_color)
                if opp_threat >= 4:
                    return 940
                my_potential = self._potential_line_score(board, r, c, my_color)
                if my_potential >= 4:
                    return 930
                # fallback to normal score below if none of the above match

            if (r, c) in heart_coords:
                try:
                    simulated = copy.deepcopy(game_state)
                    simulated = self.rule.generateSuccessor(simulated, action, self.id)
                    temp_board = simulated.board.chips
                    if all(temp_board[y][x] == my_color for y, x in heart_coords):
                        return 1000
                except:
                    pass

            seq_info, _ = self.rule.checkSeq(board, plr_state, (r, c))
            if seq_info and seq_info["num_seq"] > 0:
                if any(coord in corner_coords for coord in seq_info.get("sequence", [])):
                    return 110
                return 999

            if (r, c) in heart_coords:
                temp_board = [row[:] for row in board]
                temp_board[r][c] = my_color
                if all(temp_board[y][x] == my_color for y, x in heart_coords):
                    return 100
                score += 20

            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < 10 and 0 <= nc < 10:
                        if board[nr][nc] == my_color:
                            score += 1

            score += max(5 - (abs(r - 4.5) + abs(c - 4.5)), 0)
            score += self._potential_line_score(board, r, c, my_color) * 10

            opp_threat = self._block_opponent_potential_line_score(board, r, c, opp_color)
            if opp_threat >= 4:
                score += 50
            elif opp_threat == 3:
                score += 25
            elif opp_threat == 2:
                score += 10

        elif action["type"] == "remove":
            r, c = action["coords"]
            if board[r][c] != opp_color:
                return 0

            if self._is_part_of_opponent_line(board, r, c, opp_color):
                score += 60

            if (r, c) in heart_coords:
                opp_heart = sum(1 for y, x in heart_coords if board[y][x] == opp_color)
                if opp_heart >= 3:
                    return 90
                score += 30

            score += max(5 - (abs(r - 4.5) + abs(c - 4.5)), 0)

        elif action["type"] == "trade":
            my_hand = plr_state.hand
            dead_count = 0
            for card in my_hand:
                coords = COORDS.get(card, [])
                if not coords or all(board[r][c] != EMPTY for r, c in coords):
                    dead_count += 1

            if dead_count >= 2:
                return 40
            elif dead_count == 1:
                return 15
            else:
                return 1

        return score

    def _potential_line_score(self, board, r, c, my_color):
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1),
                      (-1, -1), (1, 1), (-1, 1), (1, -1)]
        max_count = 0
        for dr, dc in directions:
            count = 1
            for d in [1, -1]:
                for step in range(1, 5):
                    nr = r + dr * step * d
                    nc = c + dc * step * d
                    if 0 <= nr < 10 and 0 <= nc < 10:
                        if board[nr][nc] == my_color:
                            count += 1
                        else:
                            break
                    else:
                        break
            max_count = max(max_count, count)
        return max_count if max_count >= 2 else 0

    def _block_opponent_potential_line_score(self, board, r, c, opp_color):
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1),
                      (-1, -1), (1, 1), (-1, 1), (1, -1)]
        max_count = 0
        for dr, dc in directions:
            count = 0
            for d in [1, -1]:
                for step in range(1, 5):
                    nr = r + dr * step * d
                    nc = c + dc * step * d
                    if 0 <= nr < 10 and 0 <= nc < 10:
                        if board[nr][nc] == opp_color:
                            count += 1
                        elif board[nr][nc] == EMPTY:
                            continue
                        else:
                            break
                    else:
                        break
            max_count = max(max_count, count)
        return max_count

    def _is_part_of_opponent_line(self, board, r, c, opp_color):
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1),
                      (-1, -1), (1, 1), (-1, 1), (1, -1)]
        for dr, dc in directions:
            count = 1
            for d in [1, -1]:
                for step in range(1, 5):
                    nr = r + dr * step * d
                    nc = c + dc * step * d
                    if 0 <= nr < 10 and 0 <= nc < 10:
                        if board[nr][nc] == opp_color:
                            count += 1
                        else:
                            break
                    else:
                        break
            if count >= 3:
                return True
        return False

    def SelectAction(self, actions, game_state):
        scored = []
        for action in actions:
            score = self.heuristic(game_state, action)
            tie_breaker = self._secondary_score(action)
            scored.append((score, tie_breaker, action))

        if not scored:
            return random.choice(actions)

        scored.sort(key=lambda x: (-x[0], -x[1]))
        return scored[0][2]

    def _secondary_score(self, action):
        if action["type"] != "place" or action["coords"] is None:
            return 0
        r, c = action["coords"]
        return max(5 - (abs(r - 4.5) + abs(c - 4.5)), 0)
    


#——————————————————————————————————————————————————————————————————————————————————————————#


# from template import Agent
# from Sequence.sequence_model import SequenceGameRule
# from Sequence.sequence_model import SequenceState
# from Sequence.sequence_utils import EMPTY
# from Sequence.sequence_model import COORDS
# import random
# import time
# import heapq
# import copy

# heart_coords = [(4, 4), (4, 5), (5, 4), (5, 5)]
# corner_coords = [(0, 0), (0, 9), (9, 0), (9, 9)]
# class myAgent(Agent):
#     def __init__(self, _id):
#         super().__init__(_id)
#         self.id = _id
#         self.rule = SequenceGameRule(2)
#         self.max_time = 0.9
#         # self.branching_limit = 30  # maximum to expand 10 next actions 
    
#     # Greedy
#     def heuristic(self, game_state, action):
#         plr_state = game_state.agents[self.id]
#         board = game_state.board.chips
#         my_color = plr_state.colour
#         opp_color = plr_state.opp_colour
#         # Rule-based shortcut — try forming sequence immediately
#         try:
#             simulated = copy.deepcopy(game_state)
#             simulated = self.rule.generateSuccessor(simulated, action, self.id)
#             temp_board = simulated.board.chips
#             # top priority for Heart of Board
#             if all(temp_board[y][x] == my_color for y, x in heart_coords):
#                 return 1000
            
#             # second priority for forming a sequence
#             plr_sim = simulated.agents[self.id]
#             if action["type"] == "place" and action["coords"] is not None:
#                 seq_info, _ = self.rule.checkSeq(temp_board, plr_sim, action["coords"])
#                 if seq_info and seq_info["num_seq"] > 0:
#                     if any(coord in corner_coords for coord in seq_info.get("sequence", [])):
#                         return 110  # use corner to form a sequence
#                     return 999
                
#         except Exception as e:
#             print(f"[rule-based shortcut error] {e}")
#         score = 0

#         if action["type"] == "place":
#             r, c = action["coords"]

#             # form sequence
#             seq_info, _ = self.rule.checkSeq(board, plr_state, (r, c))
#             if seq_info and seq_info["num_seq"] > 0:
#                 return 99

#             # take Heart of the Board
#             if (r, c) in heart_coords:
#                 temp_board = [row[:] for row in board]
#                 temp_board[r][c] = my_color
#                 if all(temp_board[y][x] == my_color for y, x in heart_coords):
#                     return 100
#                 score += 20

#             # surrounding my chips
#             for dr in [-1, 0, 1]:
#                 for dc in [-1, 0, 1]:
#                     nr, nc = r + dr, c + dc
#                     if 0 <= nr < 10 and 0 <= nc < 10:
#                         if board[nr][nc] == my_color:
#                             score += 1

#             # board of heart priority
#             score += max(5 - (abs(r - 4.5) + abs(c - 4.5)), 0)

#         elif action["type"] == "remove":
#             r, c = action["coords"]
#             if board[r][c] != opp_color:
#                 return 0  # not remove 

#             # break potential sequence
#             if self._is_part_of_opponent_line(board, r, c, opp_color):
#                 score += 60

#             # break Heart of Board
#             if (r, c) in heart_coords:
#                 opp_heart = sum(1 for y, x in heart_coords if board[y][x] == opp_color)
#                 if opp_heart >= 3:
#                     return 90  # remove Heart of Board immediately
#                 score += 30

#             # centre preference
#             score += max(5 - (abs(r - 4.5) + abs(c - 4.5)), 0)


#         elif action["type"] == "trade":
#             my_hand = game_state.agents[self.id].hand
#             board = game_state.board.chips

#             dead_count = 0
#             for card in my_hand:
#                 coords = COORDS.get(card, [])
#                 if not coords or all(board[r][c] != EMPTY for r, c in coords):
#                     dead_count += 1

#             if dead_count >= 2:
#                 return 40  # more than 2 dead cards 
#             elif dead_count == 1:
#                 return 15  # one dead card
#             else:
#                 return 1  # no dead card, no need to trade
#         return score
    
#     def SelectAction(self, actions, game_state):
#         # K = 15
#         # limited_actions = actions[:K]  # take first K actions only
#         scored = []

#         # only considers first K actions
#         for action in actions:  
#             score = self.heuristic(game_state, action)
#             scored.append((score, action)) 

#         if not scored:
#             return random.choice(actions)

#         max_score = max(score for score, _ in scored)
#         best_actions = [action for score, action in scored if score == max_score]
        
#         return random.choice(best_actions)
    
#     def _is_part_of_opponent_line(self, board, r, c, opp_color):
#         directions = [(-1, 0), (1, 0), (0, -1), (0, 1),
#                     (-1, -1), (1, 1), (-1, 1), (1, -1)]
#         for dr, dc in directions:
#             count = 1  # include this position
#             for d in [1, -1]:
#                 for step in range(1, 5):
#                     nr = r + dr * step * d
#                     nc = c + dc * step * d
#                     if 0 <= nr < 10 and 0 <= nc < 10:
#                         if board[nr][nc] == opp_color:
#                             count += 1
#                         else:
#                             break
#                     else:
#                         break
#             if count >= 3:
#                 return True
#         return False

#————————————————————————————————————————————————————————————————————————————————————————————#
    # def heuristic(self, game_state, action):
    #     start = time.time()
    #     print(f"[heuristic] Start evaluating {action}")
        
    #     plr_state = game_state.agents[self.id]
    #     board = game_state.board.chips
    #     my_color = plr_state.colour
    #     opp_color = plr_state.opp_colour

    #     if action["coords"] is not None:
    #         r, c = action["coords"]
    #     else:
    #         r = c = -1
    #     score = 0

    #     if action["type"] == "place":
    #         print(f"[heuristic] Type: PLACE {action}")
    #         play_card = action.get("play_card")
    #         is_double_j = play_card in ['jd', 'jc']
    #         seq_info, _ = self.rule.checkSeq(board, plr_state, (r, c))
    #         if seq_info is not None and seq_info['num_seq'] > 0:
    #             return 99 if not is_double_j else 98
            
    #         if (r, c) in heart_coords:    
    #             print("2.1")         
    #             temp_board = [row[:] for row in board]
    #             temp_board[r][c] = my_color
    #             if all(temp_board[y][x] == my_color for y, x in heart_coords):
    #                 return 999
                
    #         my_neighbors = 0
    #         for dr in [-1, 0, 1]:
    #             for dc in [-1, 0, 1]:
    #                 if dr == 0 and dc == 0:
    #                     continue
    #                 nr, nc = r + dr, c + dc
    #                 if 0 <= nr < 10 and 0 <= nc < 10:
    #                     if board[nr][nc] == my_color:
    #                         my_neighbors += 1
    #         score += my_neighbors * (2.5 if is_double_j else 2)


    #         directions = [(-1, 0), (0, -1), (-1, -1), (-1, 1)]
    #         for dr, dc in directions:
    #             count = 1
    #             for step in range(1, 5):
    #                 nr, nc = r + step * dr, c + step * dc
    #                 if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == opp_color:
    #                     count += 1
    #                 else:
    #                     break
    #             for step in range(1, 5):
    #                 nr, nc = r - step * dr, c - step * dc
    #                 if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == opp_color:
    #                     count += 1
    #                 else:
    #                     break
    #             if count >= 4:
    #                 score += 40 if is_double_j else 30
    #             elif count == 3:
    #                 score += 15

    #         if plr_state.completed_seqs >= 1:
    #             existing_seq_coords = set()
    #             for i in range(10):
    #                 for j in range(10):
    #                     if board[i][j] == plr_state.seq_colour:
    #                         existing_seq_coords.add((i, j))
    #             if (r, c) in existing_seq_coords:
    #                 score += 10

    #         for dr, dc in directions:
    #             count = 1
    #             for step in range(1, 5):
    #                 nr, nc = r + step * dr, c + step * dc
    #                 if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] in [my_color, EMPTY]:
    #                     count += 1
    #                 else:
    #                     break
    #             for step in range(1, 5):
    #                 nr, nc = r - step * dr, c - step * dc
    #                 if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] in [my_color, EMPTY]:
    #                     count += 1
    #                 else:
    #                     break
    #             if count >= 5:
    #                 score += count * 1.5

    #         dist_to_center = abs(r - 4.5) + abs(c - 4.5)
    #         score += max(5 - dist_to_center, 0) * 0.5

    #         corners = [(0, 0), (0, 9), (9, 0), (9, 9)]
    #         min_dist_to_corner = min(abs(r - cr) + abs(c - cc) for cr, cc in corners)
    #         score += max(5 - min_dist_to_corner, 0)

    #         return score

    #     elif action["type"] == "remove":
    #         print(f"[heuristic] Type: REMOVE {action}")
    #         if (r, c) in heart_coords and board[r][c] == opp_color:
    #             opp_heart = sum(1 for y, x in heart_coords if board[y][x] == opp_color)
    #             if opp_heart == 3:
    #                 score += 40
    #             if opp_heart == 2:
    #                 score += 15

    #         my_neighbors = 0
    #         opp_neighbors = 0
    #         for dr in [-1, 0, 1]:
    #             for dc in [-1, 0, 1]:
    #                 if dr == 0 and dc == 0:
    #                     continue
    #                 nr, nc = r + dr, c + dc
    #                 if 0 <= nr < 10 and 0 <= nc < 10:
    #                     if board[nr][nc] == my_color:
    #                         my_neighbors += 1
    #                     elif board[nr][nc] == opp_color:
    #                         opp_neighbors += 1
    #         score += (4 - opp_neighbors) * 2
    #         score += my_neighbors * 1.5

    #         for dr, dc in [(-1, 0), (0, -1), (-1, -1), (-1, 1)]:
    #             count = 1
    #             for step in range(1, 5):
    #                 nr, nc = r + step * dr, c + step * dc
    #                 if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == opp_color:
    #                     count += 1
    #                 else:
    #                     break
    #             for step in range(1, 5):
    #                 nr, nc = r - step * dr, c - step * dc
    #                 if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == opp_color:
    #                     count += 1
    #                 else:
    #                     break
    #             if count >= 4:
    #                 score += 40
    #             elif count == 3:
    #                 score += 15
    #         return score

    #     elif action["type"] == "trade":
    #         print(f"[heuristic] Type: TRADE {action}")
    #         draft_card = action["draft_card"]
    #         if draft_card is None:
    #             return -99

    #         hand_cards = plr_state.hand
    #         for r, c in COORDS[draft_card]:
    #             if board[r][c] == EMPTY:
    #                 score += 1.5
    #                 dist_to_center = abs(r - 4.5) + abs(c - 4.5)
    #                 score += max(5 - dist_to_center, 0) * 0.5
    #                 for jr, jc in [(0, 0), (0, 9), (9, 0), (9, 9)]:
    #                     if abs(r - jr) <= 1 and abs(c - jc) <= 1:
    #                         score += 1.5

    #                 my_neighbors = 0
    #                 for dr in [-1, 0, 1]:
    #                     for dc in [-1, 0, 1]:
    #                         if dr == 0 and dc == 0:
    #                             continue
    #                         nr, nc = r + dr, c + dc
    #                         if 0 <= nr < 10 and 0 <= nc < 10:
    #                             if board[nr][nc] == my_color:
    #                                 my_neighbors += 1
    #                 score += my_neighbors * 0.6

    #                 for dr, dc in [(-1, 0), (0, -1), (-1, -1), (-1, 1)]:
    #                     count = 1
    #                     for step in range(1, 5):
    #                         nr, nc = r + step * dr, c + step * dc
    #                         if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == opp_color:
    #                             count += 1
    #                         else:
    #                             break
    #                     for step in range(1, 5):
    #                         nr, nc = r - step * dr, c - step * dc
    #                         if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == opp_color:
    #                             count += 1
    #                         else:
    #                             break
    #                     if count >= 4:
    #                         score += 4

    #         if draft_card in hand_cards:
    #             score += 1.5

    #         return score
        
    #     return score

#————————————————————————————————————————————————————————————————————————————————————————————————#
    
    
    # # fake BFS
    # def SelectAction(self, actions, game_state):
    #     start_time = time.time()
    #     best_action = None
    #     best_score = float('-inf')
    #     max_depth = 2  # set the max depth

    #     # each node is a (priority_score, depth, action_seq)
    #     count = 0
    #     frontier = []

    #     for action in actions[:self.branching_limit]:
    #         try:
    #             score = self.heuristic(game_state, action)
    #             heapq.heappush(frontier, (-score, 1, count, [action]))
    #             count += 1
    #         except Exception as e:
    #             print(f"[initial action goes wrong] {e}")
    #             continue

    #     while frontier and time.time() - start_time < self.max_time:
    #         neg_score, depth, _, action_seq = heapq.heappop(frontier)
    #         first_action = action_seq[0]

    #         if depth == max_depth:
    #             if -neg_score > best_score:
    #                 best_score = -neg_score
    #                 best_action = first_action
    #             continue

    #         for next_action in actions[:self.branching_limit]:
    #             try:
    #                 new_score = self.heuristic(game_state, next_action)
    #                 heapq.heappush(frontier, (-(new_score), depth + 1, count, action_seq + [next_action]))
    #                 count += 1
    #             except Exception as e:
    #                 print(f"[expanding actions go wrong] {e}")
    #                 continue

    #     return best_action if best_action else random.choice(actions)


    # ————————————————————————————————————————————————————————————————————————————————————————————————#
    
