from __future__ import absolute_import
from matplotlib import pyplot as plt
from preprocess import get_data, get_next_batch
from visualize import visualize_loss, visualize_results
from models.cnn import CNN
from models.mlp import MLP

import os
import torch
import torch.nn.functional as F
import numpy as np
import math
from tqdm import tqdm

# ensures that we run only on cpu
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

def train(model, optimizer, train_inputs, train_labels):
    '''
    Trains the model on all of the inputs and labels for one epoch. You should shuffle your inputs
    and labels.
    :param model: the initialized model to use for the forward pass and backward pass
    :param optimizer: the optimizer for updating model parameters
    :param train_inputs: train inputs shape (num_inputs, num_channels, height, width)
    :param train_labels: train labels, shape (num_labels,)
    :return: average training accuracy for this epoch
    '''
    model.train()

    num_examples = train_inputs.shape[0]
    batch_size = model.batch_size
    num_batches = math.ceil(num_examples / batch_size)

    # Shuffle once per epoch
    perm = torch.randperm(num_examples)
    train_inputs = train_inputs[perm]
    train_labels = train_labels[perm]

    total_acc = 0.0

    with tqdm(range(num_batches), desc="  train", unit="batch", leave=False,
              bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]{postfix}") as pbar:
        for batch_idx in pbar:

            batch_inputs, batch_labels = get_next_batch(
                batch_idx, train_inputs, train_labels, batch_size
            )

            optimizer.zero_grad()

            logits = model(batch_inputs)
            loss = model.loss(logits, batch_labels)

            loss.backward()
            optimizer.step()

            batch_acc = model.accuracy(logits, batch_labels).item()
            total_acc += batch_acc

            model.loss_list.append(loss.item())

            pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{batch_acc:.3f}")

    # TODO: Return average accuracy across all batches
    return total_acc / num_batches


def test(model, test_inputs, test_labels):
    """
    Tests the model on the test inputs and labels. You should NOT randomly
    flip images or do any extra preprocessing.
    :param model: the model to test
    :param test_inputs: test data, shape (num_inputs, num_channels, height, width)
    :param test_labels: test labels, shape (num_labels,)
    :return:
        test accuracy: average accuracy across all batches
        test preds: all of the model's predictions for each of the test inputs
    """
    # NOTE: You might find it helpful to copy some of the printing logic from train()
    # NOTE: Don't forget to put your model in eval mode!
    model.eval()

    num_examples = test_inputs.shape[0]
    batch_size = model.batch_size
    num_batches = math.ceil(num_examples / batch_size)

    total_acc = 0.0
    all_logits = []

    with torch.no_grad():
        for batch_idx in range(num_batches):
            batch_inputs, batch_labels = get_next_batch(
                batch_idx, test_inputs, test_labels, batch_size
            )

            logits = model(batch_inputs)

            batch_acc = model.accuracy(logits, batch_labels).item()
            total_acc += batch_acc

            all_logits.append(logits)

    all_logits = torch.cat(all_logits, dim=0)

    return total_acc / num_batches, all_logits


def main():
    '''
    Read in CIFAR10 data (limited to 2 classes), initialize your model, and train and
    test your model for a number of epochs. We recommend that you train for
    10 epochs and at most 25 epochs.
    :return: None
    '''
    # TODO: Use the autograder filepaths to get data before submitting to autograder.
    #       Use the local filepaths when running on your local machine.
    AUTOGRADER_TRAIN_FILE = '../data/train'
    AUTOGRADER_TEST_FILE = '../data/test'

    LOCAL_TRAIN_FILE = './data/train'
    LOCAL_TEST_FILE = './data/test'

    # Load data
    # TODO: main() pt 1
    # Load your testing and training data using the get_data function
    #train_inputs, train_labels = get_data(LOCAL_TRAIN_FILE, [3,5])
    #test_inputs, test_labels = get_data(LOCAL_TEST_FILE, [3,5])
    train_inputs, train_labels = get_data(AUTOGRADER_TRAIN_FILE, [3,5])
    test_inputs, test_labels = get_data(AUTOGRADER_TEST_FILE, [3,5])
    # Initialize model
    # TODO: main() pt 2
    # Initialize your model and optimizer
    
    #model = MLP([3,5])
    model = CNN([3,5])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # TODO: main() pt 3
    # Train your model for multiple epochs
    # TODO: main() pt 4
    # Test your model
    num_epochs = 15
    max_epochs = 25

    for epoch in range(num_epochs):
        train_acc = train(model, optimizer, train_inputs, train_labels)
        test_acc, test_logits = test(model, test_inputs, test_labels)
        print(f"Epoch {epoch+1}: Train Acc = {train_acc:.4f}, Test Acc = {test_acc:.4f}")
        #if test_acc > 0.62:
        if test_acc > 0.7:
            print("Reached 70% accuracy. Stopping early.")
            break
        if epoch+1 >= max_epochs:
            break
    # TODO: main() pt 5
    # Save your predictions as either "predictions_cnn.npy" or "predictions_mlp.npy"
    #   depending on which model you are using
    preds = torch.argmax(test_logits, dim=1).numpy()
    #np.save("predictions_mlp.npy", preds)
    np.save("predictions_cnn.npy", preds)

if __name__ == '__main__':
    main()