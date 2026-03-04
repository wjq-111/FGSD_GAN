import time
from train_text import train
from generate import generate
from args import args
import utils
import torch
import os
from Model.New_Model_NSCT import Generator
# os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
# flag=1
# if flag == 1:
#     IS_TRAINING = True
# else:
#     IS_TRAINING = False
IS_TRAINING = True
def load_model(model_path):
    G_model = Generator()
    G_model.load_state_dict(torch.load(model_path))
    print('# generator parameters:', sum(param.numel() for param in G_model.parameters()))
    G_model.eval()
    G_model.cuda()
    return G_model


def main():
        print("\nBegin to generate pictures ...\n")

        model_name = '0.00018.model'

        # test_imgs_path= "./test_imgs/tno/"
        # test_pet1_path = "test_imgs/test54/lung/PET/"
        # test_ct1_path = "test_imgs/test54/lung/CT/"

        test_pet1_path = "EXP1/PET/"
        test_ct1_path = "EXP1/CT/"

        print('TNO date set begin to test')
        result = "full"
        model_path = os.path.join(os.getcwd(), 'encoder_models_training', model_name)
        with torch.no_grad():
            model = load_model(model_path)
            model.eval()
            model.cuda()
            begin = time.time()
            for i in range(20):
                    index = i + 1
                    ir_path = test_pet1_path + str(index) + ".jpg"
                    vis_path = test_ct1_path + str(index) + ".jpg"
                    print(ir_path)
                    generate(model, ir_path, vis_path, result, index, mode='L')
            end = time.time()
            print("consumption time of generating:%s " % (end - begin))

if __name__ == "__main__":

    main()