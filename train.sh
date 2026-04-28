# recommended paddle.__version__ == 3.0.0
python3 -m paddle.distributed.launch --log_dir=./log/ --gpus '0,1,2,3,4,5,6,7'  tools/train.py -c configs/rec/PP-OCRv5/PP-OCRv5_server_rec.yml


#### ---------------------------------------------------------- train
python3 -u  tools/train.py -c configs/det/PP-OCRv5/PP-OCRv5_server_det.yml

# 防止训练任务停止后却没有释放显存
# ps -ef | grep python | grep train.py 

#### ----------------------------------------------------------  val
## 1. 采用 训练模型直接推理    --------   训练后直观的观看训练后的效果!!!
python tools/infer_det.py -c configs/det/PP-OCRv5/PP-OCRv5_server_det.yml -o Global.checkpoints=output/PP-OCRv5_server_det-pretrained/best_accuracy.pdparams PostProcess.unclip_ratio=0.8 PostProcess.box_thresh=0.2  PostProcess.box_type=poly   Global.infer_img=train_data/det_data_qiyu/train/aijianzhengquan-banktoquan-jingjian.png

python tools/infer_det.py -c configs/det/PP-OCRv5/PP-OCRv5_server_det.yml -o Global.checkpoints=output/PP-OCRv5_server_det-pretrained/best_accuracy.pdparams PostProcess.unclip_ratio=1.5 PostProcess.box_thresh=0.2  PostProcess.box_type=quad   Global.infer_img=train_data/det_data_qiyu/test/


### 3. 模型评估
#--------------- 训练后的最后模型
python tools/eval.py  -c configs/det/PP-OCRv5/PP-OCRv5_server_det_only_eval.yml -o Global.checkpoints="output/PP-OCRv5_server_det-pretrained/best_accuracy.pdparams"
[2026/04/28 14:28:14] ppocr INFO: precision:0.7770120053357048
[2026/04/28 14:28:14] ppocr INFO: recall:0.8456327123155093
[2026/04/28 14:28:14] ppocr INFO: hmean:0.8098713938129996
[2026/04/28 14:28:14] ppocr INFO: fps:10.444904755050619
#--------------- 官方的server模型
python tools/eval.py  -c configs/det/PP-OCRv5/PP-OCRv5_server_det_only_eval.yml -o Global.checkpoints="weights/PP-OCRv5_server_det_pretrained.pdparams"
[2026/04/28 14:29:50] ppocr INFO: precision:0.7535606387570134
[2026/04/28 14:29:50] ppocr INFO: recall:0.8449068473263973
[2026/04/28 14:29:50] ppocr INFO: hmean:0.7966237025208167
[2026/04/28 14:29:50] ppocr INFO: fps:9.834965575425716



## 2. 采用 测试模型推理
### a. 模型转换
python tools/export_model.py -c configs/det/ch_PP-OCRv4/ch_PP-OCRv4_det_teacher.yml -o Global.checkpoints=./output/ch_PP-OCRv4-teacher-9-9/iter_epoch_60.pdparams Global.save_inference_dir=./inference/iter_epoch_60-9-9/
### b. 推理
python tools/infer/predict_det.py --image_dir=train_data/det_bookspine_text/val --det_model_dir=./inference/iter_epoch_60-9-9/  --det_db_unclip_ratio=0.4 --det_db_box_thresh=0.4








python tools/infer_det.py -c configs/det/PP-OCRv5/PP-OCRv5_server_det.yml \
-o Global.checkpoints=weights/PP-OCRv5_server_det_pretrained.pdparams \
PostProcess.unclip_ratio=0.8 \
PostProcess.box_thresh=0.2  \
PostProcess.box_type=quad  \
Global.infer_img=train_data/det_data_qiyu/val/aijianzhengquan-lock.png
