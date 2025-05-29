#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
独立的贪心最佳优先搜索 Agent - 专门对抗Minimax
所有代码都在一个文件中，避免导入问题
"""

import time
import random
import math
from collections import defaultdict
import heapq
import threading
from queue import Queue

# 导入必要的游戏模块
from Sequence.sequence_model import SequenceGameRule as GameRule
from Sequence.sequence_model import COORDS
from Sequence.sequence_utils import EMPTY

# 基础Agent类（内嵌）
class Agent(object):
    def __init__(self, _id):
        self.id = _id
        super().__init__()

    def SelectAction(self, actions, game_state):
        return random.choice(actions)

class myAgent(Agent):
    def __init__(self, _id):
        super().__init__(_id)
        self.id = _id
        self.rule = GameRule(2)
        self.TIME_LIMIT = 0.95  # 保守的时间限制
        self.STARTUP_TIME = 15.0  # 启动时间
        
        # 启动时间跟踪
        self.start_time = time.time()
        self.startup_used = False
        self.move_count = 0
        
        # 贪心搜索相关
        self.heuristic_cache = {}
        self.pattern_cache = {}
        self.threat_cache = {}
        
        # 反minimax策略权重 - 🔥 大幅优化版本
        self.anti_minimax_weights = {
            'immediate_win': 5000000,      # 🚀 大幅提高立即获胜权重
            'block_opponent_win': 3000000,  # 🚀 大幅提高阻挡权重
            'create_multiple_threats': 150000,  # 🚀 大幅提高多重威胁
            'center_dominance': 80000,      # 🚀 大幅提高中心控制
            'sequence_4_threat': 70000,     # 🚀 大幅提高4连威胁
            'sequence_3_threat': 35000,     # 🚀 大幅提高3连威胁
            'fork_attack': 60000,           # 🚀 大幅提高叉攻权重
            'tempo_control': 50000,         # 🚀 大幅提高节奏控制
            'position_value': 12000,        # 🚀 提高位置价值
            'mobility_advantage': 20000,    # 🚀 提高移动优势
            'jack_control': 25000,          # 🚀 提高Jack控制
            'dead_card_penalty': -5000,     # 🚀 加重死牌惩罚
            'defensive_structure': 40000,   # 🚀 提高防御结构
            'opponent_mobility_limit': 25000, # 🚀 提高限制对手
            'early_game_bonus': 15000,      # 🚀 提高开局奖励
            'endgame_bonus': 20000,         # 🚀 提高残局奖励
            'pattern_completion': 80000,    # 🚀 大幅提高模式完成
            'opponent_pattern_break': 60000, # 🚀 大幅提高破坏对手模式
            
            # 🔥 新增反Minimax专用权重
            'minimax_disruption': 100000,   # 专门破坏Minimax计划
            'tempo_steal': 75000,           # 抢夺节奏主导权
            'chaos_creation': 50000,        # 创造混乱局面
            'early_pressure': 45000,        # 早期施压
            'corner_control': 30000,        # 角落控制
            'edge_dominance': 25000,        # 边缘优势
            'anti_depth_search': 40000,     # 反深度搜索
            'forced_response': 55000,       # 迫使对手响应
        }
        
        # 预计算数据
        self._precompute_patterns()
        self._precompute_position_values()
        
        # 游戏状态分析
        self.game_phase = "opening"
        self.opponent_style = "unknown"
        self.critical_positions = set()
        
        # 🔥 新增：对手Agent识别系统
        self.opponent_agent_type = "unknown"
        self.opponent_moves_history = []
        self.opponent_analysis = {
            'move_times': [],           # 每步用时
            'position_preferences': [], # 位置偏好
            'strategy_patterns': [],    # 策略模式
            'decision_consistency': 0,  # 决策一致性
            'depth_indicators': [],     # 深度搜索指标
        }
        
        # 🚀 新增：异步分析系统
        self.analysis_queue = Queue()
        self.analysis_results = {}
        self.analysis_thread = None
        self.analysis_lock = threading.Lock()
        self.pending_analysis = []  # 待分析的游戏状态
        
        # Agent特征模式库
        self.agent_signatures = {
            'minimax': {
                'avg_move_time': (0.8, 1.0),      # 接近时间限制
                'center_preference': 0.6,          # 中等中心偏好
                'defensive_ratio': 0.4,            # 较高防御比例
                'consistency_threshold': 0.8,      # 高一致性
                'depth_pattern': 'uniform',        # 均匀深度
                'opening_style': 'balanced',       # 平衡开局
            },
            'random': {
                'avg_move_time': (0.01, 0.1),     # 很快
                'center_preference': 0.25,         # 随机中心偏好
                'defensive_ratio': 0.2,            # 低防御
                'consistency_threshold': 0.2,      # 低一致性
                'depth_pattern': 'none',           # 无深度
                'opening_style': 'chaotic',        # 混乱开局
            },
            'greedy': {
                'avg_move_time': (0.1, 0.3),      # 较快
                'center_preference': 0.7,          # 高中心偏好
                'defensive_ratio': 0.3,            # 中等防御
                'consistency_threshold': 0.6,      # 中等一致性
                'depth_pattern': 'shallow',        # 浅层搜索
                'opening_style': 'aggressive',     # 激进开局
            },
            'mcts': {
                'avg_move_time': (0.7, 0.95),     # 接近时间限制
                'center_preference': 0.5,          # 中等中心偏好
                'defensive_ratio': 0.35,           # 中等防御
                'consistency_threshold': 0.7,      # 较高一致性
                'depth_pattern': 'variable',       # 可变深度
                'opening_style': 'exploratory',    # 探索性开局
            },
            'alpha_beta': {
                'avg_move_time': (0.6, 0.9),      # 较长但不满
                'center_preference': 0.65,         # 较高中心偏好
                'defensive_ratio': 0.45,           # 较高防御
                'consistency_threshold': 0.85,     # 很高一致性
                'depth_pattern': 'deep',           # 深度搜索
                'opening_style': 'positional',     # 位置性开局
            }
        }
        
        # 反minimax特殊策略
        self.minimax_counter_strategies = {
            'early_center_rush': True,
            'multiple_threat_creation': True,
            'tempo_disruption': True,
            'defensive_positioning': True
        }
        
    def _precompute_patterns(self):
        """预计算重要模式"""
        # 获胜模式
        self.winning_patterns = []
        
        # 水平、垂直、对角线模式
        directions = [(0,1), (1,0), (1,1), (1,-1)]
        
        for r in range(10):
            for c in range(10):
                for dr, dc in directions:
                    pattern = []
                    for i in range(5):
                        nr, nc = r + i*dr, c + i*dc
                        if 0 <= nr < 10 and 0 <= nc < 10:
                            pattern.append((nr, nc))
                    if len(pattern) == 5:
                        self.winning_patterns.append(pattern)
        
        # 中心控制模式
        self.center_pattern = [(4,4), (4,5), (5,4), (5,5)]
        
        # 关键交叉点
        self.critical_intersections = [
            (3,3), (3,6), (6,3), (6,6),  # 外围关键点
            (2,2), (2,7), (7,2), (7,7),  # 次要关键点
        ]
    
    def _precompute_position_values(self):
        """预计算位置价值"""
        self.position_values = [[0 for _ in range(10)] for _ in range(10)]
        
        # 中心区域最高价值
        centers = [(4,4), (4,5), (5,4), (5,5)]
        for r, c in centers:
            self.position_values[r][c] = 1000
        
        # 关键交叉点
        for r, c in self.critical_intersections:
            self.position_values[r][c] = 600
        
        # 其他位置基于距离中心的远近
        for r in range(10):
            for c in range(10):
                if self.position_values[r][c] == 0:
                    # 计算到最近中心的曼哈顿距离
                    min_dist = min(abs(r-cr) + abs(c-cc) for cr, cc in centers)
                    self.position_values[r][c] = max(50, 500 - min_dist * 50)
                    
                    # 边缘位置额外奖励
                    if r in [0, 9] or c in [0, 9]:
                        self.position_values[r][c] += 100
    
    def SelectAction(self, actions, game_state):
        """主要动作选择函数 - 使用贪心最佳优先搜索"""
        try:
            start_time = time.time()
            self.move_count += 1
            
            # 安全检查
            if not actions:
                return None
            
            # 使用启动时间进行深度分析
            if not self.startup_used and (time.time() - self.start_time) < self.STARTUP_TIME:
                self._startup_analysis(game_state)
                self.startup_used = True
            
            # 更新游戏阶段
            self._update_game_analysis(game_state)
            
            # 🚀 异步启动对手分析（不阻塞主决策）
            self._start_async_opponent_analysis(game_state)
            
            # 🚀 获取之前分析的结果（如果有的话）
            self._apply_analysis_results()
            
            # 1. 立即获胜检查
            win_action = self._find_immediate_win(actions, game_state)
            if win_action:
                return win_action
            
            # 2. 阻止对手获胜（次高优先级）
            block_action = self._find_critical_block(actions, game_state)
            if block_action:
                return block_action
            
            # 🔥 新增：寻找必胜组合
            combo_action = self._find_winning_combo(actions, game_state)
            if combo_action:
                return combo_action
            
            # 3. 使用贪心最佳优先搜索
            return self._greedy_best_first_search(actions, game_state, start_time)
            
        except Exception as e:
            # 如果出现任何错误，返回随机动作
            print(f"GreedyBestFirstAgent错误: {e}")
            return random.choice(actions) if actions else None
    
    def _startup_analysis(self, game_state):
        """启动时间分析"""
        try:
            # 分析初始棋盘状态
            board = game_state.board.chips
            
            # 识别关键位置
            for pattern in self.winning_patterns:
                empty_count = sum(1 for r, c in pattern if board[r][c] == EMPTY)
                if empty_count >= 4:  # 大部分为空的模式是关键的
                    for r, c in pattern:
                        if board[r][c] == EMPTY:
                            self.critical_positions.add((r, c))
            
            # 预计算威胁模式
            self._precompute_threat_patterns()
        except:
            pass  # 启动分析失败不影响游戏
    
    def _precompute_threat_patterns(self):
        """预计算威胁模式"""
        self.threat_patterns = {
            'fork_patterns': [],  # 叉攻模式
            'tempo_patterns': [], # 节奏模式
            'defensive_patterns': [] # 防御模式
        }
        
        # 叉攻模式：能同时威胁多个方向
        for r in range(10):
            for c in range(10):
                directions = [(0,1), (1,0), (1,1), (1,-1)]
                threat_dirs = []
                for dr, dc in directions:
                    if self._can_form_threat(r, c, dr, dc):
                        threat_dirs.append((dr, dc))
                
                if len(threat_dirs) >= 2:
                    self.threat_patterns['fork_patterns'].append((r, c, threat_dirs))
    
    def _can_form_threat(self, r, c, dr, dc):
        """检查是否能在某个方向形成威胁"""
        positions = []
        for i in range(-4, 5):
            nr, nc = r + i*dr, c + i*dc
            if 0 <= nr < 10 and 0 <= nc < 10:
                positions.append((nr, nc))
        
        return len(positions) >= 5  # 至少需要5个位置来形成序列
    
    def _update_game_analysis(self, game_state):
        """更新游戏分析"""
        try:
            board = game_state.board.chips
            total_chips = sum(1 for row in board for cell in row if cell != EMPTY)
            
            # 更新游戏阶段
            if total_chips < 10:
                self.game_phase = "opening"
            elif total_chips < 40:
                self.game_phase = "middle"
            else:
                self.game_phase = "endgame"
            
            # 分析对手风格
            self._analyze_opponent_style(game_state)
        except:
            pass
    
    def _analyze_opponent_style(self, game_state):
        """分析对手风格"""
        try:
            board = game_state.board.chips
            opp_colour = game_state.agents[1-self.id].colour
            
            # 统计对手棋子分布
            opp_positions = [(r, c) for r in range(10) for c in range(10) 
                            if board[r][c] == opp_colour]
            
            if len(opp_positions) >= 3:
                # 检查是否偏好中心
                center_count = sum(1 for r, c in opp_positions 
                                 if (r, c) in self.center_pattern)
                center_ratio = center_count / len(opp_positions)
                
                if center_ratio > 0.4:
                    self.opponent_style = "center_focused"
                elif self._check_defensive_pattern(opp_positions):
                    self.opponent_style = "defensive"
                else:
                    self.opponent_style = "aggressive"
        except:
            pass
    
    def _check_defensive_pattern(self, positions):
        """检查是否是防御型模式"""
        try:
            # 简单检查：是否倾向于分散布局
            if len(positions) < 3:
                return False
            
            distances = []
            for i in range(len(positions)):
                for j in range(i+1, len(positions)):
                    r1, c1 = positions[i]
                    r2, c2 = positions[j]
                    dist = abs(r1-r2) + abs(c1-c2)
                    distances.append(dist)
            
            avg_distance = sum(distances) / len(distances)
            return avg_distance > 4  # 平均距离较大说明比较分散
        except:
            return False
    
    def _find_immediate_win(self, actions, game_state):
        """寻找立即获胜的动作"""
        try:
            my_colour = game_state.agents[self.id].colour
            
            for action in actions:
                if action.get('type') == 'place' and action.get('coords'):
                    r, c = action['coords']
                    
                    # 模拟放置
                    board_copy = [row.copy() for row in game_state.board.chips]
                    board_copy[r][c] = my_colour
                    
                    # 检查序列获胜
                    if self._check_sequence_win(board_copy, r, c, my_colour):
                        return action
                    
                    # 检查中心获胜
                    if self._check_center_win(board_copy, my_colour):
                        return action
        except:
            pass
        
        return None
    
    def _check_sequence_win(self, board, r, c, colour):
        """检查序列获胜"""
        try:
            directions = [(0,1), (1,0), (1,1), (1,-1)]
            
            for dr, dc in directions:
                count = 1
                
                # 正向计数
                nr, nc = r + dr, c + dc
                while 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == colour:
                    count += 1
                    nr += dr
                    nc += dc
                
                # 反向计数
                nr, nc = r - dr, c - dc
                while 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == colour:
                    count += 1
                    nr -= dr
                    nc -= dc
                
                if count >= 5:
                    return True
        except:
            pass
        
        return False
    
    def _check_center_win(self, board, colour):
        """检查中心获胜"""
        try:
            return all(board[r][c] == colour for r, c in self.center_pattern)
        except:
            return False
    
    def _find_critical_block(self, actions, game_state):
        """寻找关键阻挡动作"""
        try:
            opp_colour = game_state.agents[1-self.id].colour
            
            # 检查对手的威胁
            critical_threats = []
            
            for action in actions:
                if action.get('type') in ['place', 'remove'] and action.get('coords'):
                    r, c = action['coords']
                    threat_level = self._evaluate_blocking_importance(r, c, game_state, opp_colour)
                    if threat_level > 0:
                        critical_threats.append((action, threat_level))
            
            if critical_threats:
                # 选择威胁等级最高的阻挡
                critical_threats.sort(key=lambda x: x[1], reverse=True)
                return critical_threats[0][0]
        except:
            pass
        
        return None
    
    def _evaluate_blocking_importance(self, r, c, game_state, opp_colour):
        """评估阻挡的重要性"""
        try:
            board = game_state.board.chips
            importance = 0
            
            # 模拟对手在此位置放置
            board_copy = [row.copy() for row in board]
            board_copy[r][c] = opp_colour
            
            # 检查是否阻止立即获胜
            if self._check_sequence_win(board_copy, r, c, opp_colour):
                importance += 1000000
            
            if self._check_center_win(board_copy, opp_colour):
                importance += 800000
            
            # 检查是否阻止4连威胁
            threat_count = self._count_threats_at_position(board_copy, r, c, opp_colour)
            importance += threat_count * 50000
            
            return importance
        except:
            return 0
    
    def _count_threats_at_position(self, board, r, c, colour):
        """计算位置的威胁数量"""
        try:
            threats = 0
            directions = [(0,1), (1,0), (1,1), (1,-1)]
            
            for dr, dc in directions:
                line_length = self._get_line_length(board, r, c, dr, dc, colour)
                if line_length >= 4:
                    threats += 2  # 4连威胁
                elif line_length >= 3:
                    threats += 1  # 3连威胁
            
            return threats
        except:
            return 0
    
    def _get_line_length(self, board, r, c, dr, dc, colour):
        """获取连线长度"""
        try:
            count = 1
            
            # 正向
            nr, nc = r + dr, c + dc
            while 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == colour:
                count += 1
                nr += dr
                nc += dc
            
            # 反向
            nr, nc = r - dr, c - dc
            while 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == colour:
                count += 1
                nr -= dr
                nc -= dc
            
            return count
        except:
            return 1
    
    def _find_winning_combo(self, actions, game_state):
        """🔥 新增：寻找必胜组合"""
        try:
            my_colour = game_state.agents[self.id].colour
            
            # 寻找能创造多个威胁的动作
            combo_actions = []
            
            for action in actions:
                if action.get('type') == 'place' and action.get('coords'):
                    r, c = action['coords']
                    
                    # 模拟放置
                    board_copy = [row.copy() for row in game_state.board.chips]
                    board_copy[r][c] = my_colour
                    
                    # 计算创造的威胁数量
                    threat_count = self._count_threats_created(board_copy, r, c, my_colour)
                    
                    # 如果能创造2个或以上威胁，这是强力组合
                    if threat_count >= 2:
                        combo_actions.append((action, threat_count))
            
            if combo_actions:
                # 选择威胁最多的动作
                combo_actions.sort(key=lambda x: x[1], reverse=True)
                return combo_actions[0][0]
                
        except:
            pass
        
        return None
    
    def _count_threats_created(self, board, r, c, colour):
        """计算在位置(r,c)放置后创造的威胁数量"""
        try:
            threats = 0
            directions = [(0,1), (1,0), (1,1), (1,-1)]
            
            for dr, dc in directions:
                line_length = self._get_line_length(board, r, c, dr, dc, colour)
                
                # 4连是立即威胁
                if line_length >= 4:
                    threats += 2
                # 3连且有扩展空间也是威胁
                elif line_length >= 3:
                    if self._has_extension_space(board, r, c, dr, dc, colour):
                        threats += 1
            
            return threats
        except:
            return 0
    
    def _has_extension_space(self, board, r, c, dr, dc, colour):
        """检查是否有扩展空间"""
        try:
            # 检查两端是否有空位可以扩展
            # 正向检查
            nr, nc = r + dr, c + dc
            while 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == colour:
                nr += dr
                nc += dc
            
            if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == EMPTY:
                return True
            
            # 反向检查
            nr, nc = r - dr, c - dc
            while 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == colour:
                nr -= dr
                nc -= dc
            
            if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == EMPTY:
                return True
            
            return False
        except:
            return False
    
    def _greedy_best_first_search(self, actions, game_state, start_time):
        """贪心最佳优先搜索"""
        try:
            # 使用优先队列存储动作和其启发式值
            action_queue = []
            
            # 为每个动作计算启发式值
            for action in actions:
                heuristic_value = self._calculate_heuristic(action, game_state)
                # 使用负值因为heapq是最小堆，我们要最大值
                heapq.heappush(action_queue, (-heuristic_value, action))
            
            # 选择启发式值最高的动作
            if action_queue:
                _, best_action = heapq.heappop(action_queue)
                
                # 如果时间充足，进行快速验证
                if time.time() - start_time < self.TIME_LIMIT - 0.1:
                    verified_action = self._quick_verification(best_action, action_queue, game_state)
                    return verified_action
                
                return best_action
            
            return actions[0] if actions else None
        except:
            return random.choice(actions) if actions else None
    
    def _calculate_heuristic(self, action, game_state):
        """计算启发式值 - 针对反minimax优化"""
        try:
            # 缓存检查
            action_key = self._get_action_key(action, game_state)
            if action_key in self.heuristic_cache:
                return self.heuristic_cache[action_key]
            
            score = 0
            
            if action.get('type') == 'place' and action.get('coords'):
                r, c = action['coords']
                score += self._evaluate_placement_heuristic(r, c, game_state)
                
            elif action.get('type') == 'remove' and action.get('coords'):
                r, c = action['coords']
                score += self._evaluate_removal_heuristic(r, c, game_state)
                
            elif action.get('type') == 'trade':
                score += self._evaluate_trade_heuristic(action, game_state)
            
            # 缓存结果
            self.heuristic_cache[action_key] = score
            return score
        except:
            return 0
    
    def _evaluate_placement_heuristic(self, r, c, game_state):
        """评估放置动作的启发式值"""
        try:
            board = game_state.board.chips
            my_colour = game_state.agents[self.id].colour
            opp_colour = game_state.agents[1-self.id].colour
            
            score = 0
            
            # 1. 基础位置价值
            score += self.position_values[r][c]
            
            # 2. 序列威胁创建
            threat_score = self._calculate_threat_creation(r, c, board, my_colour)
            score += threat_score
            
            # 3. 多重威胁（叉攻）
            fork_score = self._calculate_fork_potential(r, c, board, my_colour)
            score += fork_score * self.anti_minimax_weights['fork_attack']
            
            # 4. 中心控制
            if (r, c) in self.center_pattern:
                center_control = self._evaluate_center_control_impact(r, c, board, my_colour)
                score += center_control * self.anti_minimax_weights['center_dominance']
            
            # 5. 节奏控制（反minimax关键）
            tempo_score = self._calculate_tempo_advantage(r, c, game_state)
            score += tempo_score * self.anti_minimax_weights['tempo_control']
            
            # 6. 限制对手移动性
            mobility_impact = self._calculate_opponent_mobility_impact(r, c, game_state)
            score += mobility_impact * self.anti_minimax_weights['opponent_mobility_limit']
            
            # 7. 防御结构
            defensive_value = self._calculate_defensive_value(r, c, board, my_colour, opp_colour)
            score += defensive_value * self.anti_minimax_weights['defensive_structure']
            
            # 🔥 新增：模式完成检查
            pattern_score = self._evaluate_pattern_completion(r, c, board, my_colour)
            score += pattern_score * self.anti_minimax_weights['pattern_completion']
            
            # 🔥 新增：破坏对手模式
            disruption_score = self._evaluate_opponent_pattern_break(r, c, board, opp_colour)
            score += disruption_score * self.anti_minimax_weights['opponent_pattern_break']
            
            # 🔥 新增：游戏阶段奖励
            if self.game_phase == "opening":
                score += self._evaluate_early_pressure(r, c, board, my_colour) * self.anti_minimax_weights['early_pressure']
                score += self.anti_minimax_weights['early_game_bonus']
            elif self.game_phase == "endgame":
                score += self.anti_minimax_weights['endgame_bonus']
            
            # 🔥 新增：反Minimax专用策略
            score += self._evaluate_minimax_disruption(r, c, game_state) * self.anti_minimax_weights['minimax_disruption']
            score += self._evaluate_tempo_steal(r, c, game_state) * self.anti_minimax_weights['tempo_steal']
            score += self._evaluate_chaos_creation(r, c, board, my_colour) * self.anti_minimax_weights['chaos_creation']
            score += self._evaluate_forced_response(r, c, board, my_colour) * self.anti_minimax_weights['forced_response']
            score += self._evaluate_anti_depth_search(r, c, game_state) * self.anti_minimax_weights['anti_depth_search']
            
            # 🔥 新增：位置控制策略
            score += self._evaluate_corner_control(r, c) * self.anti_minimax_weights['corner_control']
            score += self._evaluate_edge_dominance(r, c, board, my_colour) * self.anti_minimax_weights['edge_dominance']
            
            return score
        except:
            return 0
    
    def _calculate_threat_creation(self, r, c, board, my_colour):
        """计算威胁创建分数"""
        try:
            score = 0
            directions = [(0,1), (1,0), (1,1), (1,-1)]
            
            # 模拟放置
            board_copy = [row.copy() for row in board]
            board_copy[r][c] = my_colour
            
            for dr, dc in directions:
                line_length = self._get_line_length(board_copy, r, c, dr, dc, my_colour)
                
                if line_length >= 4:
                    score += self.anti_minimax_weights['sequence_4_threat']
                elif line_length >= 3:
                    score += self.anti_minimax_weights['sequence_3_threat']
            
            return score
        except:
            return 0
    
    def _calculate_fork_potential(self, r, c, board, my_colour):
        """计算叉攻潜力"""
        try:
            directions = [(0,1), (1,0), (1,1), (1,-1)]
            threat_directions = 0
            
            # 模拟放置
            board_copy = [row.copy() for row in board]
            board_copy[r][c] = my_colour
            
            for dr, dc in directions:
                line_length = self._get_line_length(board_copy, r, c, dr, dc, my_colour)
                if line_length >= 3:  # 至少3连才算威胁
                    threat_directions += 1
            
            # 多个方向的威胁形成叉攻
            if threat_directions >= 2:
                return threat_directions * 2
            
            return 0
        except:
            return 0
    
    def _evaluate_center_control_impact(self, r, c, board, my_colour):
        """评估中心控制影响"""
        try:
            my_centers = sum(1 for cr, cc in self.center_pattern 
                            if board[cr][cc] == my_colour or (cr, cc) == (r, c))
            
            # 非线性增长
            center_values = {1: 1, 2: 3, 3: 8, 4: 20}
            return center_values.get(my_centers, 0)
        except:
            return 0
    
    def _calculate_tempo_advantage(self, r, c, game_state):
        """计算节奏优势（反minimax关键）"""
        try:
            # 节奏优势：迫使对手响应而不是执行自己的计划
            board = game_state.board.chips
            my_colour = game_state.agents[self.id].colour
            opp_colour = game_state.agents[1-self.id].colour
            
            tempo_score = 0
            
            # 1. 创造立即威胁迫使对手响应
            board_copy = [row.copy() for row in board]
            board_copy[r][c] = my_colour
            
            immediate_threats = self._count_immediate_threats(board_copy, r, c, my_colour)
            tempo_score += immediate_threats * 100
            
            # 2. 破坏对手的计划
            disruption_score = self._calculate_plan_disruption(r, c, board, opp_colour)
            tempo_score += disruption_score
            
            return tempo_score
        except:
            return 0
    
    def _count_immediate_threats(self, board, r, c, colour):
        """计算立即威胁数量"""
        try:
            threats = 0
            directions = [(0,1), (1,0), (1,1), (1,-1)]
            
            for dr, dc in directions:
                # 检查这个方向是否形成了需要立即响应的威胁
                line_length = self._get_line_length(board, r, c, dr, dc, colour)
                if line_length >= 4:
                    threats += 2  # 4连是高威胁
                elif line_length >= 3:
                    # 检查是否有空位可以完成5连
                    if self._has_completion_space(board, r, c, dr, dc, colour):
                        threats += 1
            
            return threats
        except:
            return 0
    
    def _has_completion_space(self, board, r, c, dr, dc, colour):
        """检查是否有完成序列的空间"""
        try:
            # 检查两端是否有空位
            positions = []
            for i in range(-4, 5):
                nr, nc = r + i*dr, c + i*dc
                if 0 <= nr < 10 and 0 <= nc < 10:
                    positions.append((nr, nc, board[nr][nc]))
            
            # 寻找连续的己方棋子和空位组合
            for start in range(len(positions) - 4):
                segment = positions[start:start+5]
                my_count = sum(1 for _, _, cell in segment if cell == colour)
                empty_count = sum(1 for _, _, cell in segment if cell == EMPTY)
                
                if my_count >= 3 and empty_count >= 2:
                    return True
            
            return False
        except:
            return False
    
    def _calculate_plan_disruption(self, r, c, board, opp_colour):
        """计算对对手计划的破坏"""
        try:
            disruption = 0
            
            # 检查是否破坏对手的潜在序列
            for pattern in self.winning_patterns:
                if (r, c) in pattern:
                    opp_count = sum(1 for pr, pc in pattern if board[pr][pc] == opp_colour)
                    empty_count = sum(1 for pr, pc in pattern if board[pr][pc] == EMPTY)
                    
                    # 如果对手在这个模式中有优势，破坏它
                    if opp_count >= 2 and empty_count >= 3:
                        disruption += opp_count * 50
            
            return disruption
        except:
            return 0
    
    def _calculate_opponent_mobility_impact(self, r, c, game_state):
        """计算对对手移动性的影响"""
        try:
            # 简化计算：检查是否占据了关键交叉点
            if (r, c) in self.critical_intersections:
                return 100
            
            # 检查是否限制了对手的关键位置
            board = game_state.board.chips
            opp_colour = game_state.agents[1-self.id].colour
            
            limited_positions = 0
            for pattern in self.winning_patterns:
                if (r, c) in pattern:
                    opp_potential = sum(1 for pr, pc in pattern 
                                      if board[pr][pc] == opp_colour or board[pr][pc] == EMPTY)
                    if opp_potential >= 4:  # 对手有潜力的模式
                        limited_positions += 1
            
            return limited_positions * 20
        except:
            return 0
    
    def _calculate_defensive_value(self, r, c, board, my_colour, opp_colour):
        """计算防御价值"""
        try:
            defensive_score = 0
            
            # 检查是否阻止对手威胁
            for dr, dc in [(0,1), (1,0), (1,1), (1,-1)]:
                # 模拟对手在此位置放置
                board_copy = [row.copy() for row in board]
                board_copy[r][c] = opp_colour
                
                opp_line_length = self._get_line_length(board_copy, r, c, dr, dc, opp_colour)
                if opp_line_length >= 4:
                    defensive_score += 200  # 阻止4连
                elif opp_line_length >= 3:
                    defensive_score += 80   # 阻止3连
            
            return defensive_score
        except:
            return 0
    
    def _evaluate_removal_heuristic(self, r, c, game_state):
        """评估移除动作的启发式值"""
        try:
            board = game_state.board.chips
            opp_colour = game_state.agents[1-self.id].colour
            
            if board[r][c] != opp_colour:
                return -1000  # 无效移除
            
            score = 0
            
            # 1. 破坏对手序列
            disruption_score = self._calculate_sequence_disruption(r, c, board, opp_colour)
            score += disruption_score
            
            # 2. 中心控制破坏
            if (r, c) in self.center_pattern:
                score += self.anti_minimax_weights['center_dominance'] * 0.8
            
            # 3. 关键位置破坏
            if (r, c) in self.critical_intersections:
                score += 500
            
            return score
        except:
            return 0
    
    def _calculate_sequence_disruption(self, r, c, board, opp_colour):
        """计算序列破坏分数"""
        try:
            score = 0
            directions = [(0,1), (1,0), (1,1), (1,-1)]
            
            for dr, dc in directions:
                # 计算移除前的连线长度
                original_length = self._get_line_length(board, r, c, dr, dc, opp_colour)
                
                # 模拟移除
                board_copy = [row.copy() for row in board]
                board_copy[r][c] = EMPTY
                
                # 计算移除后的最大连线长度
                max_remaining = 0
                for i in range(-4, 5):
                    nr, nc = r + i*dr, c + i*dc
                    if 0 <= nr < 10 and 0 <= nc < 10 and board_copy[nr][nc] == opp_colour:
                        remaining_length = self._get_line_length(board_copy, nr, nc, dr, dc, opp_colour)
                        max_remaining = max(max_remaining, remaining_length)
                
                # 破坏价值 = 原长度 - 剩余最大长度
                disruption = original_length - max_remaining
                if disruption > 0:
                    score += disruption * 100
            
            return score
        except:
            return 0
    
    def _evaluate_trade_heuristic(self, action, game_state):
        """评估交易动作的启发式值"""
        try:
            draft_card = action.get('draft_card')
            play_card = action.get('play_card')
            
            score = 0
            
            # Jack牌价值最高
            if draft_card in ['jd', 'jc', 'jh', 'js']:
                score += self.anti_minimax_weights['jack_control']
            
            # 检查获得的牌是否有用
            if self._is_card_useful(draft_card, game_state):
                score += 200
            
            # 检查丢弃的牌是否是死牌
            if self._is_dead_card(play_card, game_state):
                score += 100
            else:
                score += self.anti_minimax_weights['dead_card_penalty']
            
            return score
        except:
            return 0
    
    def _is_card_useful(self, card, game_state):
        """检查牌是否有用"""
        try:
            if card in ['jd', 'jc', 'jh', 'js']:
                return True
            
            positions = COORDS.get(card, [])
            board = game_state.board.chips
            
            # 检查是否有空位可以放置
            return any(board[r][c] == EMPTY for r, c in positions)
        except:
            return False
    
    def _is_dead_card(self, card, game_state):
        """检查是否是死牌"""
        try:
            if card in ['jd', 'jc', 'jh', 'js']:
                return False
            
            positions = COORDS.get(card, [])
            board = game_state.board.chips
            
            # 如果所有位置都被占据，则是死牌
            return all(board[r][c] != EMPTY for r, c in positions)
        except:
            return False
    
    def _quick_verification(self, best_action, action_queue, game_state):
        """快速验证最佳动作"""
        try:
            # 如果队列中还有其他高分动作，进行简单比较
            if len(action_queue) > 0:
                _, second_best = heapq.heappop(action_queue)
                
                # 简单的二次验证
                best_score = self._calculate_heuristic(best_action, game_state)
                second_score = self._calculate_heuristic(second_best, game_state)
                
                # 如果分数非常接近，选择更安全的动作
                if abs(best_score - second_score) < 1000:
                    if self._is_safer_action(second_best, best_action, game_state):
                        return second_best
            
            return best_action
        except:
            return best_action
    
    def _is_safer_action(self, action1, action2, game_state):
        """比较动作的安全性"""
        try:
            # 简单的安全性检查：优先选择防御性动作
            if action1.get('type') == 'remove' and action2.get('type') == 'place':
                return True
            
            # 优先选择中心位置
            if action1.get('type') == 'place' and action2.get('type') == 'place':
                r1, c1 = action1['coords']
                r2, c2 = action2['coords']
                
                if (r1, c1) in self.center_pattern and (r2, c2) not in self.center_pattern:
                    return True
            
            return False
        except:
            return False
    
    def _get_action_key(self, action, game_state):
        """获取动作的缓存键"""
        try:
            board_hash = hash(tuple(tuple(row) for row in game_state.board.chips))
            action_str = f"{action.get('type')}_{action.get('coords')}_{action.get('draft_card')}"
            return (board_hash, action_str)
        except:
            return str(action)

    def _evaluate_pattern_completion(self, r, c, board, my_colour):
        """评估模式完成度"""
        try:
            score = 0
            
            for pattern in self.winning_patterns:
                if (r, c) in pattern:
                    my_count = sum(1 for pr, pc in pattern if board[pr][pc] == my_colour)
                    empty_count = sum(1 for pr, pc in pattern if board[pr][pc] == EMPTY)
                    
                    # 如果放置后能显著推进模式完成
                    if my_count >= 2 and empty_count >= 3:
                        score += my_count * 100
                    elif my_count >= 3 and empty_count >= 2:
                        score += my_count * 200
                    elif my_count >= 4 and empty_count >= 1:
                        score += my_count * 500
            
            return score
        except:
            return 0

    def _evaluate_opponent_pattern_break(self, r, c, board, opp_colour):
        """评估对对手模式的破坏"""
        try:
            score = 0
            
            for pattern in self.winning_patterns:
                if (r, c) in pattern:
                    opp_count = sum(1 for pr, pc in pattern if board[pr][pc] == opp_colour)
                    empty_count = sum(1 for pr, pc in pattern if board[pr][pc] == EMPTY)
                    
                    # 如果对手在这个模式中有优势，破坏它价值很高
                    if opp_count >= 3 and empty_count >= 2:
                        score += opp_count * 150
                    elif opp_count >= 2 and empty_count >= 3:
                        score += opp_count * 80
                    elif opp_count >= 4 and empty_count >= 1:
                        score += opp_count * 300
            
            return score
        except:
            return 0

    def _analyze_opponent_behavior(self, game_state, start_time):
        """分析对手行为并识别Agent类型 - 优化版本"""
        try:
            # ⚡ 优化1：减少分析频率
            if self.move_count <= 2:
                return  # 前两步没有足够数据
            
            # ⚡ 优化2：只在特定步数进行完整分析
            if self.move_count not in [3, 5, 8, 12, 20]:
                return  # 只在关键步数分析
            
            # ⚡ 优化3：时间检查 - 如果已经用时过多就跳过
            elapsed = time.time() - start_time
            if elapsed > 0.5:  # 如果已经用了0.5秒，跳过分析
                return
            
            # 快速分析对手位置偏好（简化版）
            self._quick_analyze_position_preferences(game_state)
            
            # 在第5步后开始识别
            if self.move_count >= 5:
                self._quick_identify_opponent_agent_type()
                
        except:
            pass

    def _quick_analyze_position_preferences(self, game_state):
        """快速分析对手位置偏好 - 简化版本"""
        try:
            board = game_state.board.chips
            opp_colour = game_state.agents[1-self.id].colour
            
            # ⚡ 只统计对手棋子位置，不做复杂计算
            opp_positions = []
            center_count = 0
            edge_count = 0
            
            for r in range(10):
                for c in range(10):
                    if board[r][c] == opp_colour:
                        opp_positions.append((r, c))
                        # 直接在循环中计算，避免重复遍历
                        if (r, c) in self.center_pattern:
                            center_count += 1
                        if r in [0, 9] or c in [0, 9]:
                            edge_count += 1
            
            if len(opp_positions) >= 2:
                total = len(opp_positions)
                self.opponent_analysis['position_preferences'] = {
                    'center': center_count / total,
                    'edge': edge_count / total,
                    'total_positions': total
                }
                
        except:
            pass

    def _quick_identify_opponent_agent_type(self):
        """快速识别对手Agent类型 - 简化版本"""
        try:
            prefs = self.opponent_analysis.get('position_preferences')
            if not prefs:
                return
            
            # ⚡ 简化的识别逻辑，只基于关键特征
            center_pref = prefs.get('center', 0)
            total_pos = prefs.get('total_positions', 0)
            
            # 快速判断逻辑
            if center_pref > 0.6:
                # 高中心偏好 -> 可能是Minimax或Alpha-Beta
                if total_pos >= 6:  # 有足够数据
                    old_type = self.opponent_agent_type
                    self.opponent_agent_type = "minimax"
                    if old_type != self.opponent_agent_type:
                        print(f"🎯 第{self.move_count}步快速识别: {self.opponent_agent_type} (中心偏好: {center_pref:.2f})")
            elif center_pref < 0.2:
                # 低中心偏好 -> 可能是Random
                self.opponent_agent_type = "random"
                print(f"🎯 第{self.move_count}步快速识别: {self.opponent_agent_type} (中心偏好: {center_pref:.2f})")
            else:
                # 中等偏好 -> 可能是Greedy或其他
                self.opponent_agent_type = "greedy"
                print(f"🎯 第{self.move_count}步快速识别: {self.opponent_agent_type} (中心偏好: {center_pref:.2f})")
                        
        except:
            pass

    def _adapt_strategy_to_opponent(self):
        """动态调整策略权重 - 🔥 激进优化版本"""
        try:
            if self.opponent_agent_type == "unknown":
                return
            
            # ⚡ 只在识别类型改变时调整权重和输出信息
            if hasattr(self, '_last_adapted_type') and self._last_adapted_type == self.opponent_agent_type:
                return  # 已经适应过这种类型，跳过
            
            # 🔥 根据识别的对手类型进行激进调整
            if self.opponent_agent_type == "minimax":
                # 🚀 对抗Minimax：极度激进的反深度搜索策略
                self.anti_minimax_weights['tempo_control'] = 80000
                self.anti_minimax_weights['create_multiple_threats'] = 200000
                self.anti_minimax_weights['fork_attack'] = 100000
                self.anti_minimax_weights['minimax_disruption'] = 150000
                self.anti_minimax_weights['tempo_steal'] = 120000
                self.anti_minimax_weights['chaos_creation'] = 80000
                self.anti_minimax_weights['forced_response'] = 90000
                self.anti_minimax_weights['anti_depth_search'] = 70000
                print("🔧 启用极度激进反Minimax策略")
                
            elif self.opponent_agent_type == "random":
                # 🚀 对抗Random：专注位置价值和模式完成
                self.anti_minimax_weights['center_dominance'] = 120000
                self.anti_minimax_weights['position_value'] = 20000
                self.anti_minimax_weights['pattern_completion'] = 100000
                self.anti_minimax_weights['early_pressure'] = 60000
                self.anti_minimax_weights['corner_control'] = 50000
                print("🔧 启用反Random策略")
                
            elif self.opponent_agent_type == "greedy":
                # 🚀 对抗Greedy：加强防御和破坏
                self.anti_minimax_weights['defensive_structure'] = 80000
                self.anti_minimax_weights['opponent_pattern_break'] = 120000
                self.anti_minimax_weights['block_opponent_win'] = 4000000
                self.anti_minimax_weights['tempo_steal'] = 60000
                print("🔧 启用反Greedy策略")
                
            elif self.opponent_agent_type == "mcts":
                # 🚀 对抗MCTS：平衡攻防，加强早期控制
                self.anti_minimax_weights['early_game_bonus'] = 25000
                self.anti_minimax_weights['center_dominance'] = 100000
                self.anti_minimax_weights['tempo_control'] = 70000
                self.anti_minimax_weights['chaos_creation'] = 60000
                print("🔧 启用反MCTS策略")
                
            elif self.opponent_agent_type == "alpha_beta":
                # 🚀 对抗Alpha-Beta：类似Minimax但更激进
                self.anti_minimax_weights['tempo_control'] = 90000
                self.anti_minimax_weights['create_multiple_threats'] = 220000
                self.anti_minimax_weights['fork_attack'] = 110000
                self.anti_minimax_weights['minimax_disruption'] = 160000
                print("🔧 启用反Alpha-Beta策略")
            
            # 记录已适应的类型
            self._last_adapted_type = self.opponent_agent_type
                
        except:
            pass

    def _start_async_opponent_analysis(self, game_state):
        """🚀 异步启动对手分析"""
        try:
            # 只在关键步数进行分析
            if self.move_count not in [3, 5, 8, 12, 20]:
                return
            
            # 如果分析线程还在运行，不启动新的分析
            if self.analysis_thread and self.analysis_thread.is_alive():
                return
            
            # 创建游戏状态的副本（避免线程安全问题）
            game_state_copy = self._copy_game_state(game_state)
            
            # 启动后台分析线程
            self.analysis_thread = threading.Thread(
                target=self._background_opponent_analysis,
                args=(game_state_copy, self.move_count),
                daemon=True  # 守护线程，主程序结束时自动结束
            )
            self.analysis_thread.start()
            
        except Exception as e:
            # 分析失败不影响主决策
            pass

    def _copy_game_state(self, game_state):
        """创建游戏状态的简化副本"""
        try:
            # 只复制我们需要的数据
            class SimpleGameState:
                def __init__(self):
                    self.board = None
                    self.agents = None
            
            copy_state = SimpleGameState()
            
            # 复制棋盘
            class SimpleBoard:
                def __init__(self):
                    self.chips = None
            
            copy_state.board = SimpleBoard()
            copy_state.board.chips = [row.copy() for row in game_state.board.chips]
            
            # 复制agent信息
            copy_state.agents = []
            for agent in game_state.agents:
                class SimpleAgent:
                    def __init__(self):
                        self.colour = None
                
                simple_agent = SimpleAgent()
                simple_agent.colour = agent.colour
                copy_state.agents.append(simple_agent)
            
            return copy_state
            
        except:
            return None

    def _background_opponent_analysis(self, game_state_copy, move_number):
        """🚀 后台对手分析（在独立线程中运行）"""
        try:
            if not game_state_copy:
                return
            
            analysis_result = {}
            
            # 快速分析对手位置偏好
            position_prefs = self._analyze_position_preferences_async(game_state_copy)
            if position_prefs:
                analysis_result['position_preferences'] = position_prefs
            
            # 快速识别对手类型
            if move_number >= 5 and position_prefs:
                agent_type = self._identify_opponent_type_async(position_prefs)
                if agent_type:
                    analysis_result['opponent_type'] = agent_type
            
            # 将结果放入队列
            with self.analysis_lock:
                self.analysis_results[move_number] = analysis_result
                
        except Exception as e:
            # 后台分析失败不影响主程序
            pass

    def _analyze_position_preferences_async(self, game_state_copy):
        """异步分析位置偏好"""
        try:
            board = game_state_copy.board.chips
            opp_colour = game_state_copy.agents[1-self.id].colour
            
            opp_positions = []
            center_count = 0
            edge_count = 0
            
            for r in range(10):
                for c in range(10):
                    if board[r][c] == opp_colour:
                        opp_positions.append((r, c))
                        if (r, c) in self.center_pattern:
                            center_count += 1
                        if r in [0, 9] or c in [0, 9]:
                            edge_count += 1
            
            if len(opp_positions) >= 2:
                total = len(opp_positions)
                return {
                    'center': center_count / total,
                    'edge': edge_count / total,
                    'total_positions': total
                }
            
            return None
            
        except:
            return None

    def _identify_opponent_type_async(self, position_prefs):
        """异步识别对手类型"""
        try:
            center_pref = position_prefs.get('center', 0)
            total_pos = position_prefs.get('total_positions', 0)
            
            if total_pos < 3:  # 数据不足
                return None
            
            # 快速判断逻辑
            if center_pref > 0.6:
                return "minimax"
            elif center_pref < 0.2:
                return "random"
            else:
                return "greedy"
                
        except:
            return None

    def _apply_analysis_results(self):
        """🚀 应用异步分析的结果"""
        try:
            with self.analysis_lock:
                # 获取最新的分析结果
                if self.analysis_results:
                    latest_move = max(self.analysis_results.keys())
                    latest_result = self.analysis_results[latest_move]
                    
                    # 更新位置偏好
                    if 'position_preferences' in latest_result:
                        self.opponent_analysis['position_preferences'] = latest_result['position_preferences']
                    
                    # 更新对手类型并调整策略
                    if 'opponent_type' in latest_result:
                        old_type = self.opponent_agent_type
                        new_type = latest_result['opponent_type']
                        
                        if old_type != new_type:
                            self.opponent_agent_type = new_type
                            print(f"🎯 第{self.move_count}步异步识别: {new_type}")
                            
                            # 立即调整策略
                            self._adapt_strategy_to_opponent()
                    
                    # 清理旧的结果（保持内存清洁）
                    old_moves = [move for move in self.analysis_results.keys() if move < latest_move - 5]
                    for move in old_moves:
                        del self.analysis_results[move]
                        
        except Exception as e:
            # 应用结果失败不影响主决策
            pass

    def _evaluate_early_pressure(self, r, c, board, my_colour):
        """评估早期压力 - 在开局阶段施加压力"""
        try:
            pressure_score = 0
            
            # 1. 占据关键交叉点
            if (r, c) in self.critical_intersections:
                pressure_score += 200
            
            # 2. 威胁多个方向
            directions = [(0,1), (1,0), (1,1), (1,-1)]
            threat_dirs = 0
            for dr, dc in directions:
                # 检查这个方向是否有潜力
                potential = 0
                for i in range(-2, 3):
                    nr, nc = r + i*dr, c + i*dc
                    if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == EMPTY:
                        potential += 1
                if potential >= 3:  # 至少3个空位
                    threat_dirs += 1
            
            pressure_score += threat_dirs * 50
            
            # 3. 距离中心的合理距离（不要太远也不要太近）
            center_dist = min(abs(r-4.5) + abs(c-4.5), abs(r-4.5) + abs(c-4.5))
            if 1 <= center_dist <= 3:  # 理想距离
                pressure_score += 30
            
            return pressure_score
        except:
            return 0

    def _evaluate_tempo_steal(self, r, c, game_state):
        """评估节奏抢夺 - 迫使对手响应而不是执行计划"""
        try:
            board = game_state.board.chips
            my_colour = game_state.agents[self.id].colour
            opp_colour = game_state.agents[1-self.id].colour
            
            tempo_score = 0
            
            # 1. 创造立即威胁
            board_copy = [row.copy() for row in board]
            board_copy[r][c] = my_colour
            
            immediate_threats = self._count_immediate_threats(board_copy, r, c, my_colour)
            tempo_score += immediate_threats * 100
            
            # 2. 破坏对手的连续性
            opp_disruption = 0
            for dr, dc in [(0,1), (1,0), (1,1), (1,-1)]:
                # 检查是否打断对手的连线
                for i in range(-4, 5):
                    nr, nc = r + i*dr, c + i*dc
                    if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == opp_colour:
                        # 检查这个位置是否在对手的连线中
                        opp_line_length = self._get_line_length(board, nr, nc, dr, dc, opp_colour)
                        if opp_line_length >= 2:
                            opp_disruption += opp_line_length * 20
            
            tempo_score += opp_disruption
            
            # 3. 占据对手想要的位置
            if self._is_opponent_target_position(r, c, board, opp_colour):
                tempo_score += 150
            
            return tempo_score
        except:
            return 0

    def _evaluate_chaos_creation(self, r, c, board, my_colour):
        """评估混乱创造 - 创造复杂局面让Minimax难以计算"""
        try:
            chaos_score = 0
            
            # 1. 创造多个分支可能性
            board_copy = [row.copy() for row in board]
            board_copy[r][c] = my_colour
            
            # 计算这个位置能影响多少个不同的模式
            affected_patterns = 0
            for pattern in self.winning_patterns:
                if (r, c) in pattern:
                    # 检查这个模式的复杂度
                    my_count = sum(1 for pr, pc in pattern if board_copy[pr][pc] == my_colour)
                    empty_count = sum(1 for pr, pc in pattern if board_copy[pr][pc] == EMPTY)
                    
                    if my_count >= 1 and empty_count >= 3:
                        affected_patterns += 1
            
            chaos_score += affected_patterns * 25
            
            # 2. 创造叉攻机会
            fork_potential = self._calculate_fork_potential(r, c, board, my_colour)
            chaos_score += fork_potential * 30
            
            # 3. 增加局面复杂度
            if self._increases_board_complexity(r, c, board):
                chaos_score += 100
            
            return chaos_score
        except:
            return 0

    def _evaluate_forced_response(self, r, c, board, my_colour):
        """评估迫使对手响应"""
        try:
            forced_score = 0
            
            # 1. 创造必须阻挡的威胁
            board_copy = [row.copy() for row in board]
            board_copy[r][c] = my_colour
            
            critical_threats = 0
            for dr, dc in [(0,1), (1,0), (1,1), (1,-1)]:
                line_length = self._get_line_length(board_copy, r, c, dr, dc, my_colour)
                if line_length >= 4:  # 4连必须阻挡
                    critical_threats += 2
                elif line_length >= 3:  # 3连也需要关注
                    if self._has_extension_space(board_copy, r, c, dr, dc, my_colour):
                        critical_threats += 1
            
            forced_score += critical_threats * 200
            
            # 2. 占据关键防守位置
            if self._is_key_defensive_position(r, c, board):
                forced_score += 150
            
            return forced_score
        except:
            return 0

    def _evaluate_minimax_disruption(self, r, c, game_state):
        """评估对Minimax算法的专门破坏"""
        try:
            disruption_score = 0
            board = game_state.board.chips
            my_colour = game_state.agents[self.id].colour
            
            # 1. 破坏Minimax的评估函数假设
            # Minimax通常假设对手会选择最优解，我们要创造非最优但有效的威胁
            if self._creates_non_obvious_threat(r, c, board, my_colour):
                disruption_score += 200
            
            # 2. 创造时间压力
            # 复杂的局面会让Minimax搜索更深，消耗更多时间
            complexity_increase = self._calculate_position_complexity(r, c, board)
            disruption_score += complexity_increase * 50
            
            # 3. 利用Minimax的搜索盲点
            if self._exploits_minimax_blindspot(r, c, game_state):
                disruption_score += 300
            
            return disruption_score
        except:
            return 0

    def _evaluate_anti_depth_search(self, r, c, game_state):
        """评估反深度搜索策略"""
        try:
            anti_depth_score = 0
            board = game_state.board.chips
            my_colour = game_state.agents[self.id].colour
            
            # 1. 创造浅层看起来不好但深层有利的局面
            if self._creates_deceptive_position(r, c, board, my_colour):
                anti_depth_score += 250
            
            # 2. 强制对手进行浅层思考
            if self._forces_immediate_response(r, c, board, my_colour):
                anti_depth_score += 200
            
            # 3. 创造动态威胁（随时间变化的威胁）
            if self._creates_dynamic_threat(r, c, board, my_colour):
                anti_depth_score += 150
            
            return anti_depth_score
        except:
            return 0

    def _evaluate_corner_control(self, r, c):
        """评估角落控制"""
        try:
            corner_score = 0
            
            # 角落位置
            corners = [(0,0), (0,9), (9,0), (9,9)]
            
            if (r, c) in corners:
                corner_score += 100
            
            # 靠近角落的位置
            for cr, cc in corners:
                dist = abs(r - cr) + abs(c - cc)
                if dist <= 2:
                    corner_score += max(0, 50 - dist * 15)
            
            return corner_score
        except:
            return 0

    def _evaluate_edge_dominance(self, r, c, board, my_colour):
        """评估边缘优势"""
        try:
            edge_score = 0
            
            # 边缘位置
            if r in [0, 9] or c in [0, 9]:
                edge_score += 80
                
                # 检查边缘连线潜力
                if r in [0, 9]:  # 水平边缘
                    horizontal_potential = 0
                    for cc in range(10):
                        if board[r][cc] == EMPTY or board[r][cc] == my_colour:
                            horizontal_potential += 1
                    edge_score += horizontal_potential * 5
                
                if c in [0, 9]:  # 垂直边缘
                    vertical_potential = 0
                    for rr in range(10):
                        if board[rr][c] == EMPTY or board[rr][c] == my_colour:
                            vertical_potential += 1
                    edge_score += vertical_potential * 5
            
            return edge_score
        except:
            return 0

    # 辅助函数
    def _is_opponent_target_position(self, r, c, board, opp_colour):
        """检查是否是对手的目标位置"""
        try:
            # 简化实现：检查对手是否在附近有棋子
            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == opp_colour:
                        return True
            return False
        except:
            return False

    def _increases_board_complexity(self, r, c, board):
        """检查是否增加棋盘复杂度"""
        try:
            # 简化实现：检查周围的空位数量
            empty_neighbors = 0
            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] == EMPTY:
                        empty_neighbors += 1
            return empty_neighbors >= 5  # 周围有很多空位说明增加了复杂度
        except:
            return False

    def _is_key_defensive_position(self, r, c, board):
        """检查是否是关键防守位置"""
        try:
            return (r, c) in self.critical_intersections
        except:
            return False

    def _creates_non_obvious_threat(self, r, c, board, my_colour):
        """创造非显而易见的威胁"""
        try:
            # 简化实现：检查是否在非中心区域创造威胁
            if (r, c) not in self.center_pattern:
                board_copy = [row.copy() for row in board]
                board_copy[r][c] = my_colour
                threats = self._count_threats_at_position(board_copy, r, c, my_colour)
                return threats > 0
            return False
        except:
            return False

    def _calculate_position_complexity(self, r, c, board):
        """计算位置复杂度"""
        try:
            complexity = 0
            # 检查周围的棋子分布
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < 10 and 0 <= nc < 10 and board[nr][nc] != EMPTY:
                        complexity += 1
            return complexity
        except:
            return 0

    def _exploits_minimax_blindspot(self, r, c, game_state):
        """利用Minimax盲点"""
        try:
            # 简化实现：在游戏早期创造长远威胁
            return self.game_phase == "opening" and self.move_count <= 10
        except:
            return False

    def _creates_deceptive_position(self, r, c, board, my_colour):
        """创造欺骗性位置"""
        try:
            # 简化实现：在边缘创造威胁
            return r in [0, 1, 8, 9] or c in [0, 1, 8, 9]
        except:
            return False

    def _forces_immediate_response(self, r, c, board, my_colour):
        """强制立即响应"""
        try:
            board_copy = [row.copy() for row in board]
            board_copy[r][c] = my_colour
            threats = self._count_immediate_threats(board_copy, r, c, my_colour)
            return threats >= 1
        except:
            return False

    def _creates_dynamic_threat(self, r, c, board, my_colour):
        """创造动态威胁"""
        try:
            # 简化实现：检查是否能在多个方向形成威胁
            directions = [(0,1), (1,0), (1,1), (1,-1)]
            threat_dirs = 0
            board_copy = [row.copy() for row in board]
            board_copy[r][c] = my_colour
            
            for dr, dc in directions:
                if self._has_extension_space(board_copy, r, c, dr, dc, my_colour):
                    threat_dirs += 1
            
            return threat_dirs >= 2
        except:
            return False 