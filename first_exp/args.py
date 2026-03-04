class args():
    epochs = 10
    batch_size = 8
    datasets_prepared = False

    train_ir = r'F:\wjq\Harvard-Medical-Image-Dataset-main\CT-MRI\CT'
    train_vi = r'F:\wjq\Harvard-Medical-Image-Dataset-main\CT-MRI\MRI'


    hight = 356
    width = 356
    image_size = 356

    save_model_dir = "encoder_models_training"
    save_loss_dir = "loss"

    cuda = 0, 1

    g_lr = 0.00008
    d_lr = 0.00008
    log_interval = 5
    log_iter = 1