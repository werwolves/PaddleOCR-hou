# recommended paddle.__version__ == 3.0.0
python3 -m paddle.distributed.launch --log_dir=./log/ --gpus '0,1,2,3,4,5,6,7'  tools/train.py -c configs/rec/PP-OCRv5/PP-OCRv5_server_rec.yml


#### ---------------------------------------------------------- train
python3 -u  tools/train.py -c configs/det/PP-OCRv5/PP-OCRv5_server_det.yml

# 防止训练任务停止后却没有释放显存
# ps -ef | grep python | grep train.py 

#### ----------------------------------------------------------  val
## 1. 采用 训练模型直接推理
python tools/infer_det.py -c configs/det/PP-OCRv5/PP-OCRv5_server_det.yml -o Global.checkpoints=output/PP-OCRv5_server_det-pretrained/best_accuracy.pdparams PostProcess.unclip_ratio=0.8 PostProcess.box_thresh=0.2  PostProcess.box_type=poly   Global.infer_img=train_data/det_data_qiyu/train/aijianzhengquan-banktoquan-jingjian.png

python tools/infer_det.py -c configs/det/PP-OCRv5/PP-OCRv5_server_det.yml -o Global.checkpoints=output/PP-OCRv5_server_det-pretrained/best_accuracy.pdparams PostProcess.unclip_ratio=1.5 PostProcess.box_thresh=0.2  PostProcess.box_type=quad   Global.infer_img=train_data/det_data_qiyu/test/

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
