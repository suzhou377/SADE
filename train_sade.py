from __future__ import print_function
import os
import copy
import torch
import time
import argparse
import numpy as np
import logging
import torch.optim as optim
import torch.nn.functional as F
from torchvision import transforms
from torch.autograd import Variable
from model.preact_resnet import PreActResNet18
from utils.function import SemanticExplor, LogitExplor, AttnFusionUpDown, SupConLoss, EMAModel
from sade import sade_loss
from utils.tiny_dataset import TinyImageNet200
parser = argparse.ArgumentParser(description='Adversarial Training')
parser.add_argument('--train-batch-size', type=int, default=128, metavar='N', help='input batch size for training (default: 128)')
parser.add_argument('--test-batch-size', type=int, default=100, metavar='N', help='input batch size for testing (default: 128)')
parser.add_argument('--epochs', type=int, default=120, metavar='N', help='number of epochs to train')
parser.add_argument('--weight-decay', default=5e-4, type=float, metavar='W')
parser.add_argument('--lr', type=float, default=0.1, metavar='LR', help='learning rate')
parser.add_argument('--momentum', type=float, default=0.9, metavar='M', help='SGD momentum')
parser.add_argument('--epsilon', default=8/255, help='radii of perturbation')
parser.add_argument('--step-size', default=2/255, help='perturb step size')
parser.add_argument('--train-num-steps', default=10, help='train perturb number of steps')
parser.add_argument('--test-num-steps', default=20, help='test perturb number of steps')
parser.add_argument('--theta1', type=int, default=1, metavar='S', help='align loss')
parser.add_argument('--theta2', type=int, default=1, metavar='S', help='semantic loss')
parser.add_argument('--theta3', type=int, default=1, metavar='S', help='consistency loss')
parser.add_argument('--theta4', type=int, default=0.1, metavar='S', help='constraint loss')
parser.add_argument('--k', type=int, default=10, metavar='S', help='exploration number')
parser.add_argument('--feat-dim', type=float, default=512, metavar='M', help='prototype tensor')
parser.add_argument('--class-num', type=float, default=200, metavar='M', help='prototype tensor')
parser.add_argument('--ema-epoch', default=76, type=int, help='Starting epoch of moving average')
parser.add_argument('--ema-decay', default=0.9995, type=float, metavar='W')
parser.add_argument('--sade-epoch', default=75, type=int, help='Starting epoch of moving average')
parser.add_argument('--seed', type=int, default=1, metavar='S', help='random seed')
parser.add_argument('--model-dir', default='./sade', help='directory of model for saving checkpoint')
args = parser.parse_args()
def makedir(path):
    if not os.path.exists(path):
        os.makedirs(path)
makedir(args.model_dir)
use_cuda = not args.no_cuda and torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")
kwargs = {'num_workers': 1, 'pin_memory': True} if use_cuda else {}
def set_seed(args):
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
set_seed(args)
def adjust_learning_rate(args, optimizer, epoch):
    lr = args.lr
    if epoch >= 75:
        lr = args.lr * 0.1
    if epoch >= 100:
        lr = args.lr * 0.01
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
class Logger(object):
    def __init__(self, path):
        self.logger = logging.getLogger()
        self.path = path
        self.set_file_logger()
    def set_file_logger(self):
        handler = logging.FileHandler(self.path, 'w+')
        self.logger.addHandler(handler)
        self.logger.setLevel(logging.INFO)
    def log(self, message):
        self.logger.info(message)
train_transform = transforms.Compose([transforms.RandomCrop(64, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor()])
test_transform = transforms.Compose([transforms.ToTensor()])
train_set = TinyImageNet200('./tiny-imagenet', train=True, download=False, transform=train_transform)
test_set = TinyImageNet200('./tiny-imagenet', train=False, download=False, transform=test_transform)
train_loader = torch.utils.data.DataLoader(train_set, batch_size=args.train_batch_size, shuffle=True, **kwargs)
test_loader = torch.utils.data.DataLoader(test_set, batch_size=args.test_batch_size, shuffle=False, **kwargs)
'''define train function'''
def train(args, model, move_average, semantic_explor, logit_explor, fusion_explor, train_loader, optimizer, contrastive, epoch):
    model.train()
    for batch_idx, (data, target, index) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        loss, robust_accuracy, natural_accuracy, pre_natural_logit = sade_loss(model=model,

                                                            semantic_explor=semantic_explor,
                                                            logit_explor=logit_explor,
                                                            fusion_explor=fusion_explor,
                                                           x_nat=data,
                                                           y=target,
                                                           contrastive=contrastive,
                                                           step_size=args.step_size,
                                                           epsilon=args.epsilon,
                                                           perturb_steps=args.train_num_steps,
                                                           theta1=args.theta1,
                                                           theta2=args.theta2,
                                                           theta3=args.theta3,
                                                           theta4=args.theta4,
                                                           k=args.k)
        loss.backward()
        optimizer.step()
        move_average.update(epoch, ema_epoch=args.ema_epoch, decay=args.ema_decay)

def main(args):
    model = PreActResNet18(num_classes=args.class_num).to(device)
    semantic_explor = SemanticExplor(dim=args.feat_dim).to(device)
    fusion_explor = AttnFusionUpDown(in_dim=args.class_num, up_dim=args.feat_dim).to(device)
    logit_explor = LogitExplor(in_dim=args.feat_dim, out_dim=args.class_num).to(device)
    optimizer = optim.SGD(list(model.parameters()) + list(semantic_explor.parameters()) + list(logit_explor.parameters()) + list(fusion_explor.parameters()),
                          lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    ema_model = copy.deepcopy(model)
    move_average = EMAModel(model=model, ema_model=ema_model, update_bn=True)
    contrastive = SupConLoss()
    start = time.time()
    logger = Logger(os.path.join(args.model_dir, 'sade.log'))
    logger.log('Using device: {}'.format(device))
    logger.log('\n')
    logger.log('Training for {} epochs'.format(args.epochs))
    logger.log('\n')
    for epoch in range(1, args.epochs + 1):
        logger.log('=============Epoch {}=============='.format(epoch))
        adjust_learning_rate(args, optimizer, epoch)
        print('=============================Training Epoch {}================================='.format(epoch))
        train(args, model, move_average, semantic_explor, logit_explor, fusion_explor, train_loader, optimizer, contrastive, epoch)
    end = time.time()
    logger.log('\n')
    logger.log('Total time: {}'.format((end - start) / 60))
    logger.log('Script Completed')
    return

if __name__ == '__main__':
    main(args)

