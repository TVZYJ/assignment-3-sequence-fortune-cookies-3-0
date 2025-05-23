from template import Agent
import random
import time
from Sequence.sequence_utils import EMPTY, JOKER
from Sequence.sequence_model import SequenceGameRule as GameRule

TIME_LIMIT = 0.95

class myAgent(Agent):
    def __init__(self, _id):
        super().__init__(_id)
        self.id = _id
        self.rule = GameRule(2)

    def SelectAction(self, actions, game_state):
        # Record start time for time cutoff
        self.start_time = time.time()
        depth_limit = 2  # shallow minimax depth

        # Default to random action
        best_action = random.choice(actions)

        # Run minimax decision
        action = self.minimax_decision(game_state, depth_limit)
        if action is not None:
            best_action = action

        return best_action

    def minimax_decision(self, root_state, depth):
        # Helper functions for minimax with alpha-beta
        def max_value(state, depth, alpha, beta):
            # Time or depth cutoff
            if depth == 0 or self.is_terminal(state) or time.time() - self.start_time > TIME_LIMIT:
                return self.evaluate(state)

            max_eval = float("-inf")
            actions = self.rule.getLegalActions(state, self.id)
            for action in actions:
                # Check time cutoff
                if time.time() - self.start_time > TIME_LIMIT:
                    print(f"[Debug] max_value timeout at depth {depth}")
                    break
                # Apply action and recurse
                self.apply_action(state, action, self.id)
                eval_score = min_value(state, depth-1, alpha, beta)
                self.undo_action(state, action, self.id)

                # Update max and alpha
                if eval_score > max_eval:
                    max_eval = eval_score
                if max_eval > alpha:
                    alpha = max_eval
                # Prune
                if beta <= alpha:
                    print(f"[Debug] Prune max_value at depth {depth}, alpha {alpha}, beta {beta}")
                    break
            return max_eval

        def min_value(state, depth, alpha, beta):
            if depth == 0 or self.is_terminal(state) or time.time() - self.start_time > TIME_LIMIT:
                return self.evaluate(state)

            min_eval = float("inf")
            opponent_id = 1 - self.id
            # Ensure opponent hand is populated
            self.ensure_opponent_hand(state, opponent_id)
            actions = self.rule.getLegalActions(state, opponent_id)

            for action in actions:
                if time.time() - self.start_time > TIME_LIMIT:
                    print(f"[Debug] min_value timeout at depth {depth}")
                    break
                self.apply_action(state, action, opponent_id)
                eval_score = max_value(state, depth-1, alpha, beta)
                self.undo_action(state, action, opponent_id)

                if eval_score < min_eval:
                    min_eval = eval_score
                if min_eval < beta:
                    beta = min_eval
                if beta <= alpha:
                    print(f"[Debug] Prune min_value at depth {depth}, alpha {alpha}, beta {beta}")
                    break
            return min_eval

        # Root of minimax
        best_action = None
        best_score = float("-inf")
        actions = self.rule.getLegalActions(root_state, self.id)
        print(f"[Debug] Root actions count = {len(actions)}")

        for action in actions:
            if time.time() - self.start_time > TIME_LIMIT:
                print("[Debug] Root loop timeout")
                break
            # Apply action
            self.apply_action(root_state, action, self.id)
            score = min_value(root_state, depth-1, float("-inf"), float("inf"))
            self.undo_action(root_state, action, self.id)

            print(f"[Debug] Root eval action {action} -> score {score}")
            if score > best_score:
                best_score = score
                best_action = action
        print(f"[Debug] Best_action={best_action}, Best_score={best_score}")
        return best_action

    def apply_action(self, state, action, agent_id):
        agent = state.agents[agent_id]
        board = state.board.chips

        if action['type'] == 'trade':
            # No board change for trade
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

    def is_terminal(self, state):
        # Game ends when draft is empty or someone has 2 sequences
        if len(state.board.draft) == 0:
            return True
        for ag in state.agents:
            if ag.completed_seqs >= 2:
                return True
        return False

    def evaluate(self, state):
        # Simple evaluation: difference in completed sequences
        my_seq = state.agents[self.id].completed_seqs
        opponent_seq = state.agents[1 - self.id].completed_seqs
        return (my_seq - opponent_seq) * 1000

    def ensure_opponent_hand(self, state, opponent_id):
        """
        If opponent hand is missing, generate a plausible hand based on used cards.
        """
        agent = state.agents[opponent_id]
        if hasattr(agent, 'hand') and agent.hand:
            return
        # Build full deck
        full_deck = [r + s for r in ['2','3','4','5','6','7','8','9','t','j','q','k','a'] for s in ['d','c','h','s']]
        full_deck *= 2  # two decks
        used = []
        # Tiles on board
        for r in range(10):
            for c in range(10):
                card = state.board.chips[r][c]
                if card not in (EMPTY, JOKER):
                    used.append(card)
        # Discards and draft
        used.extend(state.deck.discards)
        used.extend(state.board.draft)
        # Remaining cards
        remaining = [card for card in full_deck if card not in used]
        if len(remaining) < 6:
            remaining.extend(state.board.draft)
        agent.hand = random.sample(remaining, min(6, len(remaining)))
