from ultralytics import YOLO
import os
def main():
    # 1. 加载刚刚训练好的 circle_model 的最优权重
    # 请确保之前的训练已经成功跑完，并且生成了这个文件
    model = YOLO("runs/train/circle_model/weights/best.pt")

    test_images_dir = "test_images"  # 替换为你的测试图片文件夹路径
    current_dir = os.getcwd()
    project_path = os.path.join(current_dir, "runs")
    
    # source: 传入文件夹路径，YOLO 会自动遍历里面的所有图片
    # save=True: 保存画好框的图片
    # project 和 name 组合决定了保存路径：项目根目录下的 result 文件夹
    # exist_ok=True: 如果 result 文件夹已经存在，就直接覆盖写入，避免生成 result2, result3...
    results = model.predict(
        source=test_images_dir, 
        save=True, 
        conf=0.25,
        project=project_path,
        name="test_images_result",
        exist_ok=True
    )

    print("批量测试完成！请前往runs/test_images_result 查看画好框的图片。")

if __name__ == '__main__':
    main()