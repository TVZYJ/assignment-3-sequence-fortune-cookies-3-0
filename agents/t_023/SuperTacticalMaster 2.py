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
        
        # 超级战术权重系统 - 更激进的权重
        self.super_tactical_weights = {
            'instant_victory': 2000000,        # 立即获胜 - 最高优先级
            'prevent_loss': 1800000,           # 防止失败 - 次高优先级
            'quadruple_threat': 200000,        # 四重威胁 - 致命组合
            'triple_threat': 150000,           # 三重威胁
            'double_threat': 80000,            # 双重威胁
            'block_quadruple_threat': 180000,  # 阻止对手四重威胁
            'block_triple_threat': 120000,     # 阻止对手三重威胁
            'center_domination': 60000,        # 中心控制
            'sequence_extension': 40000,       # 序列扩展
            'strategic_positioning': 30000,    # 战略定位
            'opponent_disruption': 25000,      # 对手破坏
            'tempo_advantage': 15000,          # 节奏优势
            'resource_optimization': 10000,    # 资源优化
            'board_control': 20000,            # 棋盘控制
            'endgame_acceleration': 35000      # 残局加速
        }
        
        # 增强的位置评估矩阵
        self.enhanced_position_matrix = self._build_enhanced_position_matrix()
        
        # 动态策略调整
        self.strategy_mode = "ultra_aggressive"
        self.aggression_multiplier = 1.0
        
        # 游戏状态跟踪
        self.move_count = 0
        self.opponent_move_patterns = []
        self.critical_positions = set()
        self.controlled_zones = set()
        
        # 威胁分析缓存
        self.threat_cache = {}
        self.position_cache = {}
        
    def _build_enhanced_position_matrix(self):
        """构建增强的位置评估矩阵"""
        matrix = {}
        centers = [(4,4), (4,5), (5,4), (5,5)]
        
        for r in range(10):
            for c in range(10):
                value = 2000  # 提高基础值
                
                # 中心位置超级高价值
                if (r, c) in centers:
                    value += 10000  # 大幅提高中心价值
                
                # 次中心环形区域
                if abs(r - 4.5) <= 2.5 and abs(c - 4.5) <= 2.5 and (r, c) not in centers:
                    value += 5000
                
                # 对角线和关键线路
                if r == c or r + c == 9:
                    value += 3000
                
                # 战略要点
                strategic_points = [(2,2), (2,7), (7,2), (7,7), (1,4), (1,5), (8,4), (8,5), (4,1), (5,1), (4,8), (5,8)]
                if (r, c) in strategic_points:
                    value += 2000
                
                # 距离中心的非线性衰减
                center_dist = min(abs(r - 4.5) + abs(c - 4.5), 10)
                value += max(0, 2000 - center_dist * center_dist * 50)
                
                # 边缘严重惩罚
                if r in [0, 9] or c in [0, 9]:
                    value -= 1500
                
                # 角落极度惩罚
                if (r, c) in [(0,0), (0,9), (9,0), (9,9)]:
                    value -= 3000
                
                matrix[(r, c)] = max(value, 200)
        
        return matrix
    
    def SelectAction(self, actions, game_state):
        """超级战术决策函数"""
        self.move_count += 1
        turn_start = time.time()
        
        # 动态策略调整
        self._update_super_tactical_analysis(game_state)
        
        # 超级战术决策树
        decision = self._execute_super_tactical_decision_tree(actions, game_state)
        
        return decision
    
    def _update_super_tactical_analysis(self, game_state):
        """更新超级战术分析"""
        board = game_state.board.chips
        total_pieces = sum(1 for row in board for cell in row if cell != EMPTY)
        
        # 动态游戏阶段和攻击性调整
        if total_pieces < 10:
            self.strategy_mode = "ultra_aggressive_opening"
            self.aggression_multiplier = 1.5
        elif total_pieces < 30:
            self.strategy_mode = "dominant_middle"
            self.aggression_multiplier = 1.8
        else:
            self.strategy_mode = "crushing_endgame"
            self.aggression_multiplier = 2.0
        
        # 增强威胁分析
        self._analyze_super_threat_landscape(game_state)
        
        # 识别关键控制区域
        self._identify_control_zones(game_state)
    
    def _analyze_super_threat_landscape(self, game_state):
        """分析超级威胁态势"""
        board = game_state.board.chips
        my_colour = game_state.agents[self.id].colour
        opp_colour = game_state.agents[1-self.id].colour
        
        # 创建增强威胁地图
        self.my_super_threat_map = self._create_super_threat_map(board, my_colour)
        self.opp_super_threat_map = self._create_super_threat_map(board, opp_colour)
        
        # 识别超级威胁位置
        self.my_super_threats = [(pos, level) for pos, level in self.my_super_threat_map.items() if level >= 8]
        self.opp_super_threats = [(pos, level) for pos, level in self.opp_super_threat_map.items() if level >= 8]
    
    def _create_super_threat_map(self, board, colour):
        """创建超级威胁地图"""
        threat_map = {}
        
        for r in range(10):
            for c in range(10):
                if board[r][c] == EMPTY:
                    threat_level = self._calculate_super_threat_level(board, r, c, colour)
                    if threat_level > 0:
                        threat_map[(r, c)] = threat_level
        
        return threat_map
    
    def _calculate_super_threat_level(self, board, r, c, colour):
        """计算超级威胁等级"""
        board[r][c] = colour
        
        max_threat = 0
        threat_directions = []
        total_threat_value = 0
        
        for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
            line_length = self._count_line_length(board, r, c, dr, dc, colour)
            
            if line_length >= 5:
                max_threat = 15  # 立即获胜
                break
            elif line_length >= 4:
                max_threat = max(max_threat, 12)
                threat_directions.append((dr, dc, 4))
                total_threat_value += 12
            elif line_length >= 3:
                max_threat = max(max_threat, 8)
                threat_directions.append((dr, dc, 3))
                total_threat_value += 8
            elif line_length >= 2:
                max_threat = max(max_threat, 3)
                threat_directions.append((dr, dc, 2))
                total_threat_value += 3
        
        # 多方向威胁超级奖励
        if len(threat_directions) >= 4:
            max_threat += 20  # 四方向威胁
        elif len(threat_directions) >= 3:
            max_threat += 15  # 三方向威胁
        elif len(threat_directions) >= 2:
            max_threat += 10  # 双方向威胁
        
        # 强威胁组合超级奖励
        strong_threats = [t for t in threat_directions if t[2] >= 4]
        if len(strong_threats) >= 2:
            max_threat += 25  # 多个强威胁
        
        board[r][c] = EMPTY
        return max_threat
    
    def _identify_control_zones(self, game_state):
        """识别控制区域"""
        board = game_state.board.chips
        my_colour = game_state.agents[self.id].colour
        
        # 重置控制区域
        self.controlled_zones.clear()
        
        # 中心控制区域
        centers = [(4,4), (4,5), (5,4), (5,5)]
        my_center_control = sum(1 for r, c in centers if board[r][c] == my_colour)
        if my_center_control >= 2:
            self.controlled_zones.add("center")
        
        # 对角线控制
        main_diag_control = sum(1 for i in range(10) if board[i][i] == my_colour)
        anti_diag_control = sum(1 for i in range(10) if board[i][9-i] == my_colour)
        
        if main_diag_control >= 4:
            self.controlled_zones.add("main_diagonal")
        if anti_diag_control >= 4:
            self.controlled_zones.add("anti_diagonal")
    
    def _execute_super_tactical_decision_tree(self, actions, game_state):
        """执行超级战术决策树"""
        # 1. 立即获胜检查 - 最高优先级
        victory_move = self._find_super_victory_move(actions, game_state)
        if victory_move:
            return victory_move
        
        # 2. 防止立即失败 - 次高优先级
        critical_defense = self._find_super_critical_defense(actions, game_state)
        if critical_defense:
            return critical_defense
        
        # 3. 创建超级多重威胁
        super_multi_threat = self._create_super_multiple_threats(actions, game_state)
        if super_multi_threat:
            return super_multi_threat
        
        # 4. 阻止对手超级威胁
        block_super_threat = self._block_super_threats(actions, game_state)
        if block_super_threat:
            return block_super_threat
        
        # 5. 中心统治战术
        center_domination = self._execute_center_domination(actions, game_state)
        if center_domination:
            return center_domination
        
        # 6. 优化死牌和资源
        resource_optimization = self._optimize_super_resources(actions, game_state)
        if resource_optimization:
            return resource_optimization
        
        # 7. 终极战术选择
        return self._select_ultimate_tactical_move(actions, game_state)
    
    def _find_super_victory_move(self, actions, game_state):
        """寻找超级获胜移动"""
        for action in actions:
            if action.get('type') == 'place':
                if self._is_super_victory_move(action, game_state):
                    return action
        return None
    
    def _is_super_victory_move(self, action, game_state):
        """检查是否是超级获胜移动"""
        if action.get('type') != 'place':
            return False
        
        r, c = action.get('coords', (None, None))
        if r is None:
            return False
        
        # 模拟放置
        board_copy = [row.copy() for row in game_state.board.chips]
        board_copy[r][c] = game_state.agents[self.id].colour
        
        # 检查序列获胜
        seq_info, _ = self.rule.checkSeq(board_copy, 
                                        game_state.agents[self.id], 
                                        (r, c))
        
        # 检查中心获胜
        centers = [(4,4), (4,5), (5,4), (5,5)]
        center_win = all(board_copy[x][y] == game_state.agents[self.id].colour for x, y in centers)
        
        return (seq_info and seq_info.get('num_seq', 0) > 0) or center_win
    
    def _find_super_critical_defense(self, actions, game_state):
        """寻找超级关键防御"""
        opp_colour = game_state.agents[1-self.id].colour
        board = game_state.board.chips
        
        # 找到对手的超级威胁
        super_critical_threats = [pos for pos, level in self.opp_super_threats if level >= 12]
        
        if not super_critical_threats:
            return None
        
        # 寻找防御动作
        for action in actions:
            if action.get('type') == 'place':
                r, c = action['coords']
                if (r, c) in super_critical_threats:
                    return action
            elif action.get('type') == 'remove':
                r, c = action['coords']
                if self._is_super_critical_removal(board, r, c, opp_colour):
                    return action
        
        return None
    
    def _create_super_multiple_threats(self, actions, game_state):
        """创建超级多重威胁"""
        board = game_state.board.chips
        my_colour = game_state.agents[self.id].colour
        
        best_super_threat = None
        best_threat_score = 0
        
        for action in actions:
            if action.get('type') == 'place':
                r, c = action['coords']
                threat_score = self._calculate_super_threat_score(board, r, c, my_colour)
                
                if threat_score > best_threat_score:
                    best_threat_score = threat_score
                    best_super_threat = action
        
        # 更高的阈值要求
        if best_threat_score >= 8:
            return best_super_threat
        
        return None
    
    def _calculate_super_threat_score(self, board, r, c, colour):
        """计算超级威胁分数"""
        board[r][c] = colour
        
        threat_score = 0
        strong_threats = 0
        medium_threats = 0
        threat_directions = []
        
        for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
            line_length = self._count_line_length(board, r, c, dr, dc, colour)
            
            if line_length >= 4:
                strong_threats += 1
                threat_score += 8
                threat_directions.append((dr, dc, 4))
            elif line_length >= 3:
                medium_threats += 1
                threat_score += 3
                threat_directions.append((dr, dc, 3))
            elif line_length >= 2:
                threat_score += 1
                threat_directions.append((dr, dc, 2))
        
        # 超级威胁组合奖励
        if strong_threats >= 3:
            threat_score += 30  # 三个强威胁
        elif strong_threats >= 2:
            threat_score += 20  # 两个强威胁
        elif strong_threats >= 1 and medium_threats >= 2:
            threat_score += 15  # 一强两中威胁
        elif len(threat_directions) >= 3:
            threat_score += 10  # 三方向威胁
        
        board[r][c] = EMPTY
        return threat_score
    
    def _block_super_threats(self, actions, game_state):
        """阻止超级威胁"""
        opp_colour = game_state.agents[1-self.id].colour
        board = game_state.board.chips
        
        # 找到对手的危险位置
        dangerous_positions = []
        
        for r in range(10):
            for c in range(10):
                if board[r][c] == EMPTY:
                    threat_score = self._calculate_super_threat_score(board, r, c, opp_colour)
                    if threat_score >= 5:
                        dangerous_positions.append((r, c, threat_score))
        
        # 按威胁程度排序
        dangerous_positions.sort(key=lambda x: x[2], reverse=True)
        
        # 寻找阻止动作
        for action in actions:
            if action.get('type') == 'place':
                r, c = action['coords']
                for pos_r, pos_c, _ in dangerous_positions[:3]:  # 只考虑前3个最危险的
                    if (r, c) == (pos_r, pos_c):
                        return action
        
        return None
    
    def _execute_center_domination(self, actions, game_state):
        """执行中心统治"""
        board = game_state.board.chips
        centers = [(4,4), (4,5), (5,4), (5,5)]
        my_colour = game_state.agents[self.id].colour
        opp_colour = game_state.agents[1-self.id].colour
        
        # 计算中心控制状况
        my_centers = sum(1 for r, c in centers if board[r][c] == my_colour)
        opp_centers = sum(1 for r, c in centers if board[r][c] == opp_colour)
        empty_centers = [(r, c) for r, c in centers if board[r][c] == EMPTY]
        
        # 如果我们领先或平局，继续占领中心
        if my_centers >= opp_centers and empty_centers:
            for action in actions:
                if action.get('type') == 'place':
                    r, c = action['coords']
                    if (r, c) in empty_centers:
                        return action
        
        return None
    
    def _optimize_super_resources(self, actions, game_state):
        """优化超级资源"""
        board = game_state.board.chips
        
        for action in actions:
            if action.get('type') == 'trade':
                play_card = action.get('play_card')
                draft_card = action.get('draft_card')
                
                if self._is_dead_card(play_card, board):
                    # 优先获取Jack
                    if draft_card in ['jd', 'jc', 'jh', 'js']:
                        return action
                    # 或者获取超高价值牌
                    elif self._calculate_super_card_value(draft_card, board) > 2000:
                        return action
        
        return None
    
    def _select_ultimate_tactical_move(self, actions, game_state):
        """选择终极战术移动"""
        best_action = None
        best_score = float('-inf')
        
        for action in actions:
            score = self._evaluate_super_tactical_action(action, game_state)
            
            if score > best_score:
                best_score = score
                best_action = action
        
        return best_action
    
    def _evaluate_super_tactical_action(self, action, game_state):
        """超级战术评估动作"""
        board = game_state.board.chips
        my_colour = game_state.agents[self.id].colour
        opp_colour = game_state.agents[1-self.id].colour
        
        score = 0
        action_type = action.get('type')
        
        if action_type == 'place':
            r, c = action['coords']
            
            # 增强的基础位置价值
            base_value = self.enhanced_position_matrix.get((r, c), 0)
            score += base_value * self.aggression_multiplier
            
            # 超级威胁创建价值
            threat_score = self._calculate_super_threat_score(board, r, c, my_colour)
            score += threat_score * self.super_tactical_weights['sequence_extension']
            
            # 多重威胁超级奖励
            if threat_score >= 8:
                score += self.super_tactical_weights['quadruple_threat']
            elif threat_score >= 5:
                score += self.super_tactical_weights['triple_threat']
            elif threat_score >= 3:
                score += self.super_tactical_weights['double_threat']
            
            # 阻止对手威胁
            opp_threat_blocked = self.opp_super_threat_map.get((r, c), 0)
            if opp_threat_blocked >= 12:
                score += self.super_tactical_weights['block_quadruple_threat']
            elif opp_threat_blocked >= 8:
                score += self.super_tactical_weights['block_triple_threat']
            else:
                score += opp_threat_blocked * self.super_tactical_weights['opponent_disruption']
            
            # 中心控制超级奖励
            centers = [(4,4), (4,5), (5,4), (5,5)]
            if (r, c) in centers:
                score += self.super_tactical_weights['center_domination'] * self.aggression_multiplier
            
            # 棋盘控制奖励
            if "center" in self.controlled_zones:
                score += self.super_tactical_weights['board_control']
            
            # 残局加速
            if self.strategy_mode == "crushing_endgame":
                score += self.super_tactical_weights['endgame_acceleration']
            
        elif action_type == 'remove':
            r, c = action['coords']
            
            # 超级破坏价值
            if self._is_super_critical_removal(board, r, c, opp_colour):
                score += self.super_tactical_weights['opponent_disruption'] * 2
            
        elif action_type == 'trade':
            # 超级交易价值
            trade_value = self._calculate_super_trade_value(action, game_state)
            score += trade_value
        
        return score
    
    def _is_dead_card(self, card, board):
        """检查是否是死牌"""
        if card in ['jd', 'jc', 'jh', 'js']:
            return False
        
        positions = COORDS.get(card, [])
        return all(board[r][c] != EMPTY for r, c in positions)
    
    def _calculate_super_card_value(self, card, board):
        """计算超级牌价值"""
        if card in ['jd', 'jc', 'jh', 'js']:
            return 5000
        
        positions = COORDS.get(card, [])
        total_value = 0
        
        for r, c in positions:
            if board[r][c] == EMPTY:
                # 增强的位置价值
                total_value += self.enhanced_position_matrix.get((r, c), 0)
                
                # 威胁潜力价值
                threat_potential = self.my_super_threat_map.get((r, c), 0)
                total_value += threat_potential * 500
        
        return total_value
    
    def _is_super_critical_removal(self, board, r, c, opp_colour):
        """检查是否是超级关键移除"""
        if board[r][c] != opp_colour:
            return False
        
        # 检查移除后的影响
        original = board[r][c]
        board[r][c] = EMPTY
        
        impact = 0
        for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
            line_impact = self._calculate_line_disruption_impact(board, r, c, dr, dc, opp_colour)
            impact += line_impact
        
        board[r][c] = original
        return impact >= 5  # 更高的阈值
    
    def _calculate_line_disruption_impact(self, board, r, c, dr, dc, colour):
        """计算连线破坏影响"""
        forward = 0
        for i in range(1, 5):
            nr, nc = r + dr * i, c + dc * i
            if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == colour:
                forward += 1
            else:
                break
        
        backward = 0
        for i in range(1, 5):
            nr, nc = r - dr * i, c - dc * i
            if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == colour:
                backward += 1
            else:
                break
        
        total_length = forward + backward
        return total_length if total_length >= 2 else 0
    
    def _calculate_super_trade_value(self, action, game_state):
        """计算超级交易价值"""
        play_card = action.get('play_card')
        draft_card = action.get('draft_card')
        board = game_state.board.chips
        
        if self._is_dead_card(play_card, board):
            return 5000  # 交易死牌超高价值
        
        draft_value = self._calculate_super_card_value(draft_card, board)
        play_value = self._calculate_super_card_value(play_card, board)
        
        return draft_value - play_value
    
    def _count_line_length(self, board, r, c, dr, dc, colour):
        """计算连线长度"""
        count = 1  # 包括当前位置
        
        # 向前计数
        for i in range(1, 5):
            nr, nc = r + dr * i, c + dc * i
            if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == colour:
                count += 1
            else:
                break
        
        # 向后计数
        for i in range(1, 5):
            nr, nc = r - dr * i, c - dc * i
            if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == colour:
                count += 1
            else:
                break
        
        return count 