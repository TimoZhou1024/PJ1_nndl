import mynn as nn
import numpy as np
from struct import unpack
import gzip
import matplotlib.pyplot as plt
import pickle
import argparse




def load_mnist_images(path):
        with gzip.open(path, 'rb') as f:
                magic, num, rows, cols = unpack('>4I', f.read(16))
                images = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, rows * cols)
        return images


def load_mnist_labels(path):
        with gzip.open(path, 'rb') as f:
                magic, num = unpack('>2I', f.read(8))
                labels = np.frombuffer(f.read(), dtype=np.uint8)
        return labels


def main(args):
        if args.model == 'cnn':
                model = nn.models.Model_CNN()
        else:
                model = nn.models.Model_MLP()
        model.load_model(args.model_path)

        test_images_path = r'.\dataset\MNIST\t10k-images-idx3-ubyte.gz'
        test_labels_path = r'.\dataset\MNIST\t10k-labels-idx1-ubyte.gz'

        test_imgs = load_mnist_images(test_images_path).astype(np.float32) / 255.0
        test_labs = load_mnist_labels(test_labels_path)

        if args.model == 'cnn':
                test_imgs = test_imgs.reshape(-1, 1, 28, 28)

        logits = model(test_imgs)
        print(nn.metric.accuracy(logits, test_labs))

if __name__ == '__main__':
        parser = argparse.ArgumentParser()
        parser.add_argument('--model', choices=['mlp', 'cnn'], default='mlp')
        parser.add_argument('--model-path', type=str, required=True)
        args = parser.parse_args()
        main(args)