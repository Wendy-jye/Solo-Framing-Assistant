import cv2
import mediapipe as mp
import math
import time

# 初始化MediaPipe
mp_hands = mp.solutions.hands
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# 将关键点之间的距离转化为像素距离
def calculate_distance(point1, point2, image_shape):
    x1 = int(point1.x * image_shape[1])
    y1 = int(point1.y * image_shape[0])
    x2 = int(point2.x * image_shape[1])
    y2 = int(point2.y * image_shape[0])
    return math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
# MediaPipe 返回的关键点坐标是归一化坐标（范围 0~1），表示相对于图像尺寸的比例。

# ========== 画面初始化处理函数 ==========
def process_frame(image, hand_results, pose_results):

    # 获取图像尺寸
    h, w, _ = image.shape

    # 初始化状态文本
    hand_status = "None"
    pose_status = "None"

    # 自动绘制手部关键点和连线
    if hand_results and hand_results.multi_hand_landmarks:
        hand_status = "Detected"
        for hand_landmarks in hand_results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # 自动绘制姿态关键点和连线
    if pose_results and pose_results.pose_landmarks:
        pose_status = "Detected"
        mp_drawing.draw_landmarks(image, pose_results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

    # 在画面上显示状态信息
    status_text = f"Hand: {hand_status} | Pose: {pose_status}"
    cv2.putText(image, status_text, (20, 40),
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # 显示窗口标题和退出提示
    cv2.putText(image, "Gesture & Pose Detection - Debug Version", (20, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(image, "Press 'Q' to quit", (20, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    return image

# ========================================================================================================================
# 1. OK手势识别函数
def is_ok_gesture(hand_landmarks, image_shape):

    try:
        landmarks = hand_landmarks.landmark

        # 获取关键点
        thumb_tip = landmarks[mp_hands.HandLandmark.THUMB_TIP]
        index_tip = landmarks[mp_hands.HandLandmark.INDEX_FINGER_TIP]
        middle_tip = landmarks[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
        ring_tip = landmarks[mp_hands.HandLandmark.RING_FINGER_TIP]
        pinky_tip = landmarks[mp_hands.HandLandmark.PINKY_TIP]

        # 计算拇指和食指指尖的距离
        thumb_index_distance = calculate_distance(thumb_tip, index_tip, image_shape)

        # 判断拇指和食指是否足够近
        if thumb_index_distance > 30:
            return False

        # 检查其他手指是否相对伸直（与手掌根部的距离）
        wrist = landmarks[mp_hands.HandLandmark.WRIST]
        middle_dist = calculate_distance(middle_tip, wrist, image_shape)
        ring_dist = calculate_distance(ring_tip, wrist, image_shape)
        pinky_dist = calculate_distance(pinky_tip, wrist, image_shape)

        # 参考距离：食指近端指间关节(PIP)到手腕的距离
        index_pip = landmarks[mp_hands.HandLandmark.INDEX_FINGER_PIP]
        reference_dist = calculate_distance(index_pip, wrist, image_shape)

        # 其他手指应该相对伸直
        if (middle_dist > reference_dist * 1 and
            ring_dist > reference_dist * 1 and
            pinky_dist > reference_dist * 1):
            return True

        return False

    except Exception as e:
        print(f"OK手势判断错误: {e}")
        return False

# ========================================================================================================================
#  2.人物位置识别函数
def get_person_position(pose_landmarks, image_shape):

     try:
        # 如果没有检测到姿态，直接返回
        if pose_landmarks is None:
            return "未检测到"

        landmarks = pose_landmarks.landmark

        # 获取面部关键点：鼻子、左眼、右眼、左耳、右耳
        nose = landmarks[mp_pose.PoseLandmark.NOSE]
        left_eye = landmarks[mp_pose.PoseLandmark.LEFT_EYE]
        right_eye = landmarks[mp_pose.PoseLandmark.RIGHT_EYE]
        left_ear = landmarks[mp_pose.PoseLandmark.LEFT_EAR]
        right_ear = landmarks[mp_pose.PoseLandmark.RIGHT_EAR]

        # 计算头部中心点的x坐标
        center_x_norm = (nose.x + left_eye.x + right_eye.x + left_ear.x + right_ear.x) / 5

        # 转换为像素坐标
        center_x_pixel = center_x_norm * image_shape[1]

        # 计算画面中心线
        frame_center_x = image_shape[1] / 2

        # 设置阈值：画面宽度的10%作为居中范围
        threshold = image_shape[1] * 0.1

        # 计算三分线位置（像素坐标）
        left_third_line = image_shape[1] / 3
        right_third_line = image_shape[1] * 2 / 3

        # 三分线阈值（画面宽度的5%）
        third_threshold = image_shape[1] * 0.05

        # 优先判断是否在三分线上（用于构图模式）
        # 判断是否在左三分线上
        if abs(center_x_pixel - left_third_line) < third_threshold:
            return "左三分线"
        # 判断是否在右三分线上
        if abs(center_x_pixel - right_third_line) < third_threshold:
            return "右三分线"

        # 再判断常规位置（用于正常模式）
        if center_x_pixel < frame_center_x - threshold:
            return "偏左"
        elif center_x_pixel > frame_center_x + threshold:
            return "偏右"
        else:
            return "居中"

     except Exception as e:
        print(f"位置识别错误: {e}")
        return "识别错误"

# ========================================================================================================================
# 3.手指指向识别函数
def get_finger_pointing(hand_landmarks, image_shape):
    """
    识别手指指向位置（左/右）
    改进：使用角度判断，排除向上/向下的误识别
    """
    try:
        landmarks = hand_landmarks.landmark

        # 获取食指关键点
        index_tip = landmarks[mp_hands.HandLandmark.INDEX_FINGER_TIP]
        index_mcp = landmarks[mp_hands.HandLandmark.INDEX_FINGER_MCP]

        # 获取其他手指
        middle_tip = landmarks[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
        ring_tip = landmarks[mp_hands.HandLandmark.RING_FINGER_TIP]
        pinky_tip = landmarks[mp_hands.HandLandmark.PINKY_TIP]

        wrist = landmarks[mp_hands.HandLandmark.WRIST]

        # 计算参考距离
        reference_dist = calculate_distance(wrist, index_mcp, image_shape)

        # 检查食指是否伸直
        index_extended = calculate_distance(index_tip, wrist, image_shape) > reference_dist * 1.2

        # 检查其他手指是否弯曲
        middle_bent = calculate_distance(middle_tip, wrist, image_shape) < reference_dist * 1.0
        ring_bent = calculate_distance(ring_tip, wrist, image_shape) < reference_dist * 0.9
        pinky_bent = calculate_distance(pinky_tip, wrist, image_shape) < reference_dist * 0.9

        # 如果不是指向手势，返回未检测到
        if not (index_extended and middle_bent and ring_bent and pinky_bent):
            return "未检测到"

        # 获取指尖和手腕的像素坐标
        finger_x = index_tip.x * image_shape[1]
        finger_y = index_tip.y * image_shape[0]
        wrist_x = wrist.x * image_shape[1]
        wrist_y = wrist.y * image_shape[0]

        # 计算指向角度（从手腕到指尖的向量）
        dx = finger_x - wrist_x
        dy = finger_y - wrist_y
        angle = math.degrees(math.atan2(dy, dx))

        # 根据角度判断方向
        # 右指向：-45° ~ 45°（指向右方）
        # 左指向：135° ~ 225° 或 -225° ~ -135°（指向左方）
        # 上/下指向：不触发

        if -45 <= angle <= 45:
            return "右侧"
        elif 135 <= angle <= 225 or -225 <= angle <= -135:
            return "左侧"
        else:
            # 向上或向下指，不触发构图模式
            return "未检测到"

    except Exception as e:
        print(f"手指指向识别错误: {e}")
        return "未检测到"

# ========================================================================================================================
# 4.人物完整性检测函数

def is_person_complete(pose_landmarks, image_shape, margin_ratio=0.05):
    try:
        if pose_landmarks is None:
            return False

        landmarks = pose_landmarks.landmark
        h, w = image_shape[:2]

        margin = min(h, w) * margin_ratio

        # 检查面部和肩部关键点
        key_points = [
            mp_pose.PoseLandmark.NOSE,
            mp_pose.PoseLandmark.LEFT_EYE,
            mp_pose.PoseLandmark.RIGHT_EYE,
            mp_pose.PoseLandmark.LEFT_SHOULDER,
            mp_pose.PoseLandmark.RIGHT_SHOULDER
        ]

        for point_idx in key_points:
            point = landmarks[point_idx]
            x_pixel = point.x * w
            y_pixel = point.y * h

            if (x_pixel < margin or x_pixel > w - margin or
                y_pixel < margin or y_pixel > h - margin):
                return False

        return True

    except Exception as e:
        print(f"人物完整性检测错误: {e}")
        return False

# ========================================================================================================================
#  5. LED灯光控制函数

def control_led(person_position, system_mode, target_composition, person_complete):
    """
    根据系统状态控制LED灯光
        1. 人物不完整 → 红灯
        2. 三分线构图模式(composition) → 黄灯系列
        3. 正常模式(normal) → 绿灯系列
    """
    # 红灯
    if not person_complete:
        return "红灯"

    # 黄灯
    elif system_mode == "composition":
        # 左分
        if target_composition == "左侧":
            if person_position == "偏左":
                return "黄灯左"
            elif person_position == "居中":
                return "黄灯右"
            elif person_position == "偏右":
                return "黄灯右"
            else:
                return "黄灯中间"
        # 右分
        elif target_composition == "右侧":
            if person_position == "偏右":
                return "黄灯右"
            elif person_position == "居中":
                return "黄灯左"
            elif person_position == "偏左":
                return "黄灯左"
            else:
                return "黄灯中间"
        else:
            return "黄灯中间"

    #绿灯
    else:
        if person_position == "居中":
            return "绿灯"
        elif person_position == "偏左":
            return "左侧灯"
        elif person_position == "偏右":
            return "右侧灯"
        else:
            return "绿灯"

# ========================================================================================================================
def main():

    # 自动寻找可用的外接摄像头
    cap = None
    for i in range(1, 5):  # 优先尝试索引1-4（外接摄像头）
        test_cap = cv2.VideoCapture(i)
        if test_cap.isOpened():
            ret, frame = test_cap.read()
            if ret:
                cap = test_cap
                print(f"✓ 已连接外接摄像头 (索引: {i})")
                break
            else:
                test_cap.release()
        else:
            test_cap.release()

    # 如果没有找到外接摄像头，使用内置摄像头
    if cap is None:
        print("未检测到外接摄像头，使用内置摄像头...")
        cap = cv2.VideoCapture(0)

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5) as hands, \
        mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5) as pose:

        print("启动手势和姿态检测...")
        print("按 Q 键退出程序")
        print("-" * 50)
        print("功能说明:")
        print("  - OK手势: 云台居中，回到常驻识别模式")
        print("  - 食指指向左/右: 进入三分线构图模式")
        print("  - 三分线模式将持续直到OK手势")
        print("-" * 50)

        # ========== 状态跟踪变量初始化 ==========
        # OK手势状态
        ok_gesture_counter = 0
        last_ok_gesture_state = False

        # 人物位置状态
        last_position_state = None

        # 系统模式变量
        system_mode = "normal"  # normal / composition
        target_composition = None  # 目标三分线位置 ("左侧"/"右侧")

        # 手指指向状态变量
        last_finger_pointing_state = "未检测到"

        # 人物完整性状态
        last_led_state = None
        last_deviation_warning_state = None  # 记录上次是否已输出偏离警告

        # ========== 准确率统计变量（仅在退出时输出） ==========
        ok_gesture_count = 0           # OK手势识别次数
        pointing_left_count = 0        # 指向左侧识别次数
        pointing_right_count = 0       # 指向右侧识别次数
        position_left_count = 0        # 人物偏左识别次数
        position_center_count = 0      # 人物居中识别次数
        position_right_count = 0       # 人物偏右识别次数
        position_left_third_count = 0  # 左三分线识别次数
        position_right_third_count = 0 # 右三分线识别次数

        # LED圆圈绘制辅助函数
        def draw_led_circles(img, led_state):
            """绘制三个LED状态圆圈"""
            h, w = img.shape[:2]

            # 圆圈参数
            circle_radius = 20
            circle_spacing = 50
            start_x = w - 120  # 右下角位置
            start_y = h - 50

            # 三个圆圈的位置（左、中、右）
            positions = [
                (start_x, start_y),                    # 左侧灯
                (start_x + circle_spacing, start_y),   # 中间灯
                (start_x + circle_spacing * 2, start_y) # 右侧灯
            ]

            # 根据LED状态确定颜色
            left_color = (50, 50, 50)      # 默认灰色
            center_color = (50, 50, 50)
            right_color = (50, 50, 50)

            if led_state == "左侧灯":
                left_color = (0, 225, 0)     # 绿色
            elif led_state == "右侧灯":
                right_color = (0, 225, 0)    # 绿色
            elif led_state == "绿灯":
                center_color = (0, 255, 0)   # 绿色
            elif led_state == "黄灯中间":
                center_color = (0, 255, 255) # 黄色
            elif led_state == "黄灯左":
                left_color = (0, 255, 255)   # 黄色
            elif led_state == "黄灯右":
                right_color = (0, 255, 255)  # 黄色
            elif led_state == "红灯":
                left_color = (0, 0, 255)
                center_color = (0, 0, 255)
                right_color = (0, 0, 255)

            # 绘制圆圈
            for i, (x, y) in enumerate(positions):
                color = [left_color, center_color, right_color][i]
                cv2.circle(img, (x, y), circle_radius, color, -1)  # 实心圆
                cv2.circle(img, (x, y), circle_radius, (255, 255, 255), 2)  # 白色边框

        while cap.isOpened():
            success, image = cap.read()
            if not success:
                print("无法读取摄像头画面")
                continue

            # 图像处理
            image = cv2.flip(image, 1)
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # 手部检测
            hand_results = hands.process(image_rgb)
            # 姿态检测
            pose_results = pose.process(image_rgb)

            # 获取图像尺寸
            h, w, _ = image.shape

            # 处理基础画面
            image = process_frame(image, hand_results, pose_results)

            # ========== OK手势检测 ==========
            current_ok_gesture = False
            if hand_results and hand_results.multi_hand_landmarks:
                for hand_landmarks in hand_results.multi_hand_landmarks:
                    if is_ok_gesture(hand_landmarks, (h, w)):
                        ok_gesture_counter += 1
                        if ok_gesture_counter > 5:
                            current_ok_gesture = True
                            # 统计：识别到OK手势
                            ok_gesture_count += 1
                    else:
                        ok_gesture_counter = max(0, ok_gesture_counter - 1)

            # OK手势触发居中并重置模式
            if current_ok_gesture and not last_ok_gesture_state:
                print("✓ 检测到OK手势")
                cv2.putText(image, "OK Gesture Detected!", (20, 80),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                if system_mode == "composition":
                    print("退出三分线构图模式，回到常驻识别模式")
                system_mode = "normal"
                target_composition = None

            last_ok_gesture_state = current_ok_gesture

            # ========== 手指指向检测（仅在normal模式可激活） ==========
            current_finger_pointing = "未检测到"
            if system_mode == "normal" and hand_results and hand_results.multi_hand_landmarks:
                for hand_landmarks in hand_results.multi_hand_landmarks:
                    pointing_pos = get_finger_pointing(hand_landmarks, (h, w))
                    if pointing_pos != "未检测到":
                        current_finger_pointing = pointing_pos
                        # 统计：识别到指向手势
                        if pointing_pos == "左侧":
                            pointing_left_count += 1
                        elif pointing_pos == "右侧":
                            pointing_right_count += 1
                        break

            # 指向手势触发构图模式
            if current_finger_pointing != "未检测到" and last_finger_pointing_state == "未检测到":
                system_mode = "composition"
                target_composition = current_finger_pointing
                print(f"✓ 三分线构图模式激活，目标：{target_composition}三分线")

            last_finger_pointing_state = current_finger_pointing

            # ========== 人物位置检测 ==========
            current_position = get_person_position(pose_results.pose_landmarks if pose_results else None, (h, w))

            # 统计：人物位置识别次数（去重，位置变化时才统计）
            if current_position != last_position_state and current_position not in ["未检测到", "识别错误"]:
                if current_position == "偏左":
                    position_left_count += 1
                elif current_position == "居中":
                    position_center_count += 1
                elif current_position == "偏右":
                    position_right_count += 1
                elif current_position == "左三分线":
                    position_left_third_count += 1
                elif current_position == "右三分线":
                    position_right_third_count += 1

            last_position_state = current_position

            # ========== 三分线模式位置监控（不自动退出） ==========
            # 计算当前是否处于偏离状态
            is_deviation = False
            if system_mode == "composition" and target_composition and current_position not in ["未检测到", "识别错误"]:
                # 检查人物是否偏离目标三分线
                if (target_composition == "左侧" and current_position != "偏左") or \
                   (target_composition == "右侧" and current_position != "偏右"):
                    is_deviation = True

            # 只在偏离状态发生变化时输出
            if is_deviation != last_deviation_warning_state:
                last_deviation_warning_state = is_deviation

            # ========== 人物完整性检测 ==========
            person_complete = is_person_complete(pose_results.pose_landmarks if pose_results else None, (h, w))

            # ========== LED灯光控制 ==========
            led_state = control_led(current_position, system_mode, target_composition, person_complete)

            # ========== 画面显示 ==========
            # 显示系统模式提示
            if system_mode == "composition":
                # 绘制三分线辅助线（黄色）
                cv2.line(image, (w//3, 0), (w//3, h), (0, 255, 255), 2)
                cv2.line(image, (2*w//3, 0), (2*w//3, h), (0, 255, 255), 2)

                # 目标三分线高亮
                if target_composition == "左侧":
                    cv2.line(image, (w//3, 0), (w//3, h), (0, 255, 0), 4)
                elif target_composition == "右侧":
                    cv2.line(image, (2*w//3, 0), (2*w//3, h), (0, 255, 0), 4)
            else:
                # 正常模式绘制白色中心线
                cv2.line(image, (w//2, 0), (w//2, h), (255, 255, 255), 1)

            # 绘制LED状态圆圈
            draw_led_circles(image, led_state)

            # 显示画面
            cv2.imshow('Gesture & Pose Detection - Debug Version', image)

            # 退出检测
            if cv2.waitKey(5) & 0xFF == ord('q'):
                break

    # ========== 退出时输出统计报告 ==========
    print("\n" + "="*60)
    print("                    📊 识别次数统计报告")
    print("="*60)

    print("\n【手势识别统计】")
    print(f"   OK手势识别次数:           {ok_gesture_count} 次")
    print(f"   指向左侧识别次数:         {pointing_left_count} 次")
    print(f"   指向右侧识别次数:         {pointing_right_count} 次")
    print(f"   指向手势总计:             {pointing_left_count + pointing_right_count} 次")

    print("\n【人物位置识别统计】")
    print(f"   偏左识别次数:             {position_left_count} 次")
    print(f"   居中识别次数:             {position_center_count} 次")
    print(f"   偏右识别次数:             {position_right_count} 次")
    print(f"   左三分线识别次数:         {position_left_third_count} 次")
    print(f"   右三分线识别次数:         {position_right_third_count} 次")
    print(f"   人物位置总计:             {position_left_count + position_center_count + position_right_count + position_left_third_count + position_right_third_count} 次")

    print("\n【准确率计算说明】")
    print("   请将以上识别次数与您实际做出的手势次数对比：")
    print("   准确率 = 识别次数 ÷ 实际次数 × 100%")
    print("="*60 + "\n")

    cap.release()
    cv2.destroyAllWindows()
    print("程序结束")

if __name__ == "__main__":
    main()
