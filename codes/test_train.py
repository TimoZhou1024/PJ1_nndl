# An example of read in the data and train the model. The runner is implemented, while the model used for training need your implementation.
import mynn as nn
from draw_tools.plot import plot

import numpy as np
from struct import unpack
import gzip
import matplotlib.pyplot as plt
import pickle
import argparse
import os
import shutil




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


def build_model(model_name, weight_decay=0.0):
        if model_name == 'mlp':
                lambda_list = [weight_decay, weight_decay] if weight_decay > 0 else None
                return nn.models.Model_MLP([784, 600, 10], 'ReLU', lambda_list)

        model = nn.models.Model_CNN()
        if weight_decay > 0:
                for layer in model.layers:
                        if layer.optimizable:
                                layer.weight_decay = True
                                layer.weight_decay_lambda = weight_decay
        return model


def build_optimizer(opt_name, lr, model, mu):
        if opt_name == 'momentum':
                return nn.optimizer.MomentGD(init_lr=lr, model=model, mu=mu)
        return nn.optimizer.SGD(init_lr=lr, model=model)


def build_scheduler(sch_name, optimizer, milestones, gamma):
        if sch_name == 'none':
                return None
        if sch_name == 'multistep':
                return nn.lr_scheduler.MultiStepLR(optimizer=optimizer, milestones=milestones, gamma=gamma)
        return nn.lr_scheduler.ExponentialLR(optimizer=optimizer, gamma=gamma)


def main(args):
        np.random.seed(args.seed)

        train_images_path = r'.\dataset\MNIST\train-images-idx3-ubyte.gz'
        train_labels_path = r'.\dataset\MNIST\train-labels-idx1-ubyte.gz'

        imgs = load_mnist_images(train_images_path)
        labs = load_mnist_labels(train_labels_path)

        # choose some samples from train set as validation set.
        idx = np.random.permutation(np.arange(labs.shape[0]))
        # save the index.
        with open('idx.pickle', 'wb') as f:
                pickle.dump(idx, f)

        imgs = imgs[idx]
        labs = labs[idx]
        valid_imgs = imgs[:args.val_size]
        valid_labs = labs[:args.val_size]
        train_imgs = imgs[args.val_size:]
        train_labs = labs[args.val_size:]

        if args.train_limit > 0:
                train_imgs = train_imgs[:args.train_limit]
                train_labs = train_labs[:args.train_limit]
        if args.dev_limit > 0:
                valid_imgs = valid_imgs[:args.dev_limit]
                valid_labs = valid_labs[:args.dev_limit]
        # normalize from [0, 255] to [0, 1]
        train_imgs = train_imgs.astype(np.float32) / 255.0
        valid_imgs = valid_imgs.astype(np.float32) / 255.0

        model = build_model(args.model, weight_decay=args.weight_decay)
        if args.model == 'cnn':
                train_imgs = train_imgs.reshape(-1, 1, 28, 28)
                valid_imgs = valid_imgs.reshape(-1, 1, 28, 28)

        # print(f'Train samples: {train_imgs.shape[0]}, Dev samples: {valid_imgs.shape[0]}')

        optimizer = build_optimizer(args.optimizer, args.lr, model, args.mu)
        scheduler = build_scheduler(args.scheduler, optimizer, args.milestones, args.gamma)
        loss_fn = nn.op.MultiCrossEntropyLoss(model=model, max_classes=int(train_labs.max() + 1))

        runner = nn.runner.RunnerM(model, optimizer, nn.metric.accuracy, loss_fn, batch_size=args.batch_size, scheduler=scheduler)

        exp_name = f"{args.model}_{args.optimizer}"
        if args.scheduler != 'none':
                exp_name += f"_{args.scheduler}"
        if args.weight_decay > 0:
                exp_name += "_wd"

        best_dir = os.path.join('best_models', exp_name)
        os.makedirs(best_dir, exist_ok=True)
        os.makedirs('saved_models', exist_ok=True)
        os.makedirs('figs', exist_ok=True)

        runner.train([train_imgs, train_labs], [valid_imgs, valid_labs], num_epochs=args.epochs, log_iters=args.log_iters, save_dir=best_dir)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        fig.set_tight_layout(True)
        plot(runner, axes.reshape(-1))
        fig_path = os.path.join('figs', f'{exp_name}.png')
        fig.savefig(fig_path, dpi=200)
        print(f'Learning curve saved at: {fig_path}')

        src_model = os.path.join(best_dir, 'best_model.pickle')
        dst_model = os.path.join('saved_models', f'{exp_name}.pickle')
        if os.path.exists(src_model):
                shutil.copyfile(src_model, dst_model)
                print(f'Best model saved at: {dst_model}')

        print(f'Best dev accuracy: {runner.best_score:.6f}')


if __name__ == '__main__':
        parser = argparse.ArgumentParser(description='Train MLP/CNN on MNIST using numpy implementation.')
        parser.add_argument('--model', choices=['mlp', 'cnn'], default='mlp')
        parser.add_argument('--optimizer', choices=['sgd', 'momentum'], default='sgd')
        parser.add_argument('--scheduler', choices=['none', 'multistep', 'exp'], default='none')
        parser.add_argument('--lr', type=float, default=0.06)
        parser.add_argument('--mu', type=float, default=0.9)
        parser.add_argument('--gamma', type=float, default=0.5)
        parser.add_argument('--milestones', type=int, nargs='*', default=[800, 2400, 4000])
        parser.add_argument('--batch-size', type=int, default=128)
        parser.add_argument('--epochs', type=int, default=5)
        parser.add_argument('--val-size', type=int, default=10000)
        parser.add_argument('--train-limit', type=int, default=0, help='Use first N train samples after split; 0 means all.')
        parser.add_argument('--dev-limit', type=int, default=0, help='Use first N dev samples; 0 means all.')
        parser.add_argument('--weight-decay', type=float, default=0.0)
        parser.add_argument('--seed', type=int, default=309)
        parser.add_argument('--log-iters', type=int, default=100)
        args = parser.parse_args()
        main(args)