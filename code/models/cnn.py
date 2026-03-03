from __future__ import absolute_import
from preprocess import get_data, get_next_batch
from convolution.manual_convolution import ManualConv2d
from models.base_model import CifarModel

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import math


class CNN(CifarModel):
    def __init__(self, classes):
        """
        This model class will contain the architecture for your CNN that
        classifies images. Do not modify the constructor, as doing so
        will break the autograder. We have left in variables in the constructor
        for you to fill out, but you are welcome to change them if you'd like.
        """
        super(CNN, self).__init__()

        # Initialize all hyperparameters
        self.input_width = 32
        self.input_height = 32
        self.image_channels = 3
        self.num_classes = len(classes)
        self.hidden_layer_size = 256 # feel free to change this ;)
        self.batch_size = 256 # feel free to change this ;)



        # TODO: Initialize your convolutional and linear layers here
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(128 * 8 * 8, self.hidden_layer_size)
        self.dropout = nn.Dropout(0.4)
        self.fc2 = nn.Linear(self.hidden_layer_size, self.num_classes)

        self.manual_conv1 = ManualConv2d(
        in_channels=3,
        out_channels=32,
        kernel_size=3,
        stride=1,
        padding=1,
        use_bias=True)

    def forward(self, inputs):
        """
        Runs a forward pass on an input batch of images.
        :param inputs: images, shape of (num_inputs, 3, 32, 32)
        :return: logits, a matrix of shape (num_inputs, num_classes)
        """

        # TODO: Implement your forward pass here
        # Conv block 1
        #x = self.conv1(inputs)
        if self.training:
            x = self.conv1(inputs)
        else:
            self.manual_conv1.set_weights(
                self.conv1.weight,
                self.conv1.bias
            )
            x = self.manual_conv1(inputs)

        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool(x)

        # Conv block 2
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool(x)

        # Conv block 3
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)

        # Fully connected
        x = self.flatten(x)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)

        logits = self.fc2(x)

        return logits
