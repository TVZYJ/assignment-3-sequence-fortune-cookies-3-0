from template import Agent
from Sequence.sequence_model import SequenceGameRule
from Sequence.sequence_utils import EMPTY

heart_coords = [(4, 4), (4, 5), (5, 4), (5, 5)]

class myAgent(Agent):
    def __init__(self, _id):
        super().__init__(_id)
        self.id = _id
        self.game_rule = SequenceGameRule(2)

    def SelectAction(self, actions, game_state):
        board = game_state.board.chips
        plr_state = game_state.agents[self.id]
        opp_color = plr_state.opp_colour

        # two-eyed J priority 
        for action in actions:
            if action["type"] == "place" and action.get("play_card") in ["jc", "jd"]:
                r, c = action["coords"]
                # if centre
                if (r, c) in heart_coords:
                    return action
                # break opponent
                nearby_opp = 0
                for dr in [-1, 0, 1]:
                    for dc in [-1, 0, 1]:
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < 10 and 0 <= nc < 10:
                            if board[nr][nc] == opp_color:
                                nearby_opp += 1

                if nearby_opp >= 3:
                    return action
                # closer to centre 
                if abs(r - 4.5) + abs(c - 4.5) <= 2:
                    return action

        # if can form a sequence, do it
        for action in actions:
            if action["type"] == "place" and action["coords"] is not None:
                seq_info, _ = self.game_rule.checkSeq(board, plr_state, action["coords"])
                if seq_info is not None and seq_info["num_seq"] > 0:
                    return action

        # prevent opponent's Heart of the Board 
        for action in actions:
            if action["type"] == "remove":
                r, c = action["coords"]
                if (r, c) in heart_coords and board[r][c] == opp_color:
                    opp_heart = sum(1 for y, x in heart_coords if board[y][x] == opp_color)
                    if opp_heart >= 3:
                        return action

        # preferentially take Heart of the Board 
        for action in actions:
            if action["type"] == "place":
                r, c = action["coords"]
                if (r, c) in heart_coords and board[r][c] == EMPTY:
                    return action
                
        # remove opponent's center chips
        for action in actions:
            if action["type"] == "remove":
                r, c = action["coords"]
                if board[r][c] == opp_color:
                    return action

        # place chips near center
        center_priority = sorted(
            [a for a in actions if a["type"] == "place"],
            key=lambda a: abs(a["coords"][0] - 4.5) + abs(a["coords"][1] - 4.5)
        )
        if center_priority:
            return center_priority[0]

        # trade if nothing useful in hand
        for action in actions:
            if action["type"] == "trade":
                return action

        # else, random action
        import random
        return random.choice(actions)