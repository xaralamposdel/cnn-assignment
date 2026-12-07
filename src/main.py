
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.metrics import confusion_matrix, classification_report
from funcs import unpickle, evaluate_accuracy
from torchvision import transforms
import matplotlib.pyplot as plt
import torch.optim as optim
from network import Net
import torch.nn as nn
import numpy as np
import torch
import time

def main():

    # Load CIFAR-10 batches
    data_batch_1 = unpickle("data/data_batch_1")
    data_batch_2 = unpickle("data/data_batch_2")
    data_batch_3 = unpickle("data/data_batch_3")
    data_batch_4 = unpickle("data/data_batch_4")
    data_batch_5 = unpickle("data/data_batch_5")
    data_test_batch = unpickle("data/test_batch")

    # Prepare numpy arrays
    X_train = np.concatenate([
        data_batch_1[b"data"], data_batch_2[b"data"], data_batch_3[b"data"],
        data_batch_4[b"data"], data_batch_5[b"data"]
    ])
    y_train = np.concatenate([
        data_batch_1[b"labels"], data_batch_2[b"labels"], data_batch_3[b"labels"],
        data_batch_4[b"labels"], data_batch_5[b"labels"]
    ])

    X_test = data_test_batch[b"data"]
    y_test = data_test_batch[b"labels"]

    # Reshape to (N, 3, 32, 32)
    X_train = X_train.reshape(-1, 3, 32, 32)
    X_test = X_test.reshape(-1, 3, 32, 32)

    # Convert to tensors
    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.long)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.long)


    # Train and Validation Split
    full_train = TensorDataset(X_train, y_train)
    val_size = int(0.2 * len(full_train))
    train_size = len(full_train) - val_size
    train_subset, val_subset = random_split(full_train, [train_size, val_size])

    # Extract tensors
    X_train = torch.stack([full_train[i][0] for i in train_subset.indices])
    y_train = torch.stack([full_train[i][1] for i in train_subset.indices])

    X_val = torch.stack([full_train[i][0] for i in val_subset.indices])
    y_val = torch.stack([full_train[i][1] for i in val_subset.indices])

    # Scale 0–255 -> 0–1
    X_train /= 255.0
    X_val /= 255.0
    X_test /= 255.0

    # Compute mean and std for normalization
    mean = X_train.mean(dim=(0,2,3))
    std  = X_train.std(dim=(0,2,3))

    # Data Augmentation and Normalization
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(
            brightness=0.1,
            contrast=0.1,
            saturation=0.1,
            hue=0.1
        ),
        transforms.RandomPerspective(distortion_scale=0.5, p=0.5),
        transforms.Normalize(mean, std)
    ])

    test_transform = transforms.Compose([
        transforms.Normalize(mean, std)
    ])

    X_train = torch.stack([train_transform(img) for img in X_train])
    X_val   = torch.stack([test_transform(img) for img in X_val])
    X_test  = torch.stack([test_transform(img) for img in X_test])

    # Final sets and loaders
    trainset = TensorDataset(X_train, y_train)
    valset   = TensorDataset(X_val, y_val)
    testset  = TensorDataset(X_test, y_test)

    trainloader = DataLoader(trainset, batch_size=128, shuffle=True)
    valloader   = DataLoader(valset, batch_size=128, shuffle=False)
    testloader  = DataLoader(testset, batch_size=128, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = Net().to(device)
    print(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    #optimizer = optim.Adam(net.parameters(), lr=0.001, weight_decay=1e-5)
    optimizer = optim.SGD(net.parameters(), lr=0.1, weight_decay=5e-4, momentum=0.9)
    #lr_scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.05, patience=5, min_lr=0.00001)
    lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=120)

    # TRAINING LOOP
    start = time.time()
    def accuracy(outputs, labels):
        preds = outputs.argmax(dim=1)
        return (preds == labels).float().mean().item()

    for epoch in range(120): # 120 epochs
        net.train()
        running_loss = 0
        train_acc_sum = 0
        batches = 0

        for inputs, labels in trainloader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            train_acc_sum += accuracy(outputs, labels)
            batches += 1

        train_loss = running_loss / batches
        train_acc = train_acc_sum / batches

        # Validation
        net.eval()
        val_loss_sum = 0
        val_acc_sum = 0
        val_batches = 0

        with torch.no_grad():
            for inputs, labels in valloader:
                inputs, labels = inputs.to(device), labels.to(device)

                outputs = net(inputs)
                loss = criterion(outputs, labels)

                val_loss_sum += loss.item()
                val_acc_sum += accuracy(outputs, labels)
                val_batches += 1

        val_loss = val_loss_sum / val_batches
        val_acc = val_acc_sum / val_batches

        print(f"Epoch {epoch+1:02d} "
            f"| Train Loss: {train_loss:.4f} "
            f"| Train Acc: {train_acc:.4f} "
            f"| Val Loss: {val_loss:.4f} "
            f"| Val Acc: {val_acc:.4f}")
        
        lr_scheduler.step()

    end = time.time()
    train_time = end - start
    print("Training complete in %.2f seconds" % train_time)

    train_acc, train_labels, train_preds = evaluate_accuracy(trainloader, net, device, set_name="Train")
    test_acc, test_labels, test_preds = evaluate_accuracy(testloader, net, device, set_name="Test")

    # Accuracy per class
    classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
            'dog', 'frog', 'horse', 'ship', 'truck']

    print("\n📊 Accuracy ανά κατηγορία:")
    class_correct = [0.] * len(classes)
    class_total = [0.] * len(classes)

    for i in range(len(test_labels)):
        label = test_labels[i]
        pred = test_preds[i]
        if label == pred:
            class_correct[label] += 1
        class_total[label] += 1

    for i in range(len(classes)):
        acc = 100 * class_correct[i] / class_total[i] if class_total[i] > 0 else 0
        print(f"{classes[i]:10s}: {acc:.2f}%")


    # Confusion Matrix
    cm = confusion_matrix(test_labels, test_preds)
    print("\n📊 Confusion Matrix:")
    print(cm)
    
    # Classification Report
    print("\n📋 Classification Report:")
    print(classification_report(test_labels, test_preds, target_names=classes))

    '''
    # KNN1 Classifier
    print('---------------------------------')
    print('KNN1 Classifier')

    # Initialize the KNN1 classifier
    knn1 = KNeighborsClassifier(n_neighbors=1)

    # Train the KNN1 classifier
    start = time.time()
    knn1.fit(X_train, y_train)
    end = time.time()
    train_time = end - start
    print(f"Training Time: {train_time} seconds")

    # Train score for the KNN1 classifier
    start = time.time()
    train_score = knn1.score(X_train, y_train)
    end = time.time()
    trainscore_time = end - start
    print(f"Train Score Calculation Time: {trainscore_time} seconds")

    # Test score for the KNN1 classifier
    start = time.time()
    test_score = knn1.score(X_test, y_test)
    end = time.time()
    testscore_time = end - start
    print(f"Test Score Calculation Time: {testscore_time} seconds")

    # Print scores for the KNN1 classifier
    print(f"Train Score: {train_score}")
    print(f"Test Score: {test_score}")
    print('---------------------------------')




    # KNN3 Classifier
    print('---------------------------------')
    print('KNN3 Classifier')

    # Initialize the KNN3 classifier
    knn3 = KNeighborsClassifier(n_neighbors=3)

    # Train the KNN3 classifier
    start = time.time()
    knn3.fit(X_train, y_train)
    end = time.time()
    train_time = end - start
    print(f"Training Time: {train_time} seconds")

    # Train score for the KNN3 classifier
    start = time.time()
    train_score = knn3.score(X_train, y_train)
    end = time.time()
    trainscore_time = end - start
    print(f"Train Score Calculation Time: {trainscore_time} seconds")

    # Test score for the KNN3 classifier
    start = time.time()
    test_score = knn3.score(X_test, y_test)
    end = time.time()
    testscore_time = end - start
    print(f"Test Score Calculation Time: {testscore_time} seconds")

    # Print scores for the KNN3 classifier
    print(f"Train Score: {train_score}")
    print(f"Test Score: {test_score}")
    print('---------------------------------')



    # NC Classifier
    print('---------------------------------')
    print('NC Classifier')

    # Initialize the NC classifier
    nc = NearestCentroid()

    # Train the NC classifier
    start = time.time()
    nc.fit(X_train, y_train)
    end = time.time()
    train_time = end - start
    print(f"Training Time: {train_time} seconds")

    # Train score for the NC classifier
    start = time.time()
    train_score = nc.score(X_train, y_train)
    end = time.time()
    trainscore_time = end - start
    print(f"Train Score Calculation Time: {trainscore_time} seconds")

    # Test score for the NC classifier
    start = time.time()
    test_score = nc.score(X_test, y_test)
    end = time.time()
    testscore_time = end - start
    print(f"Test Score Calculation Time: {testscore_time} seconds")

    # Print scores for the NC classifier
    print(f"Train Score: {train_score}")
    print(f"Test Score: {test_score}")
    print('---------------------------------')




    # Calculate and display the mean image for the 'cat' category
    X_train2 = np.concatenate([b[b'data'] for b in [data_batch_1, data_batch_2, data_batch_3, data_batch_4, data_batch_5, data_test_batch]])
    y_train2 = np.concatenate([b[b'labels'] for b in [data_batch_1, data_batch_2, data_batch_3, data_batch_4, data_batch_5, data_test_batch]])
    cat_images = X_train2[np.array(y_train2) == 3]
    cat_mean = np.mean(cat_images, axis=0)
    cat_mean_image = cat_mean.reshape(3, 32, 32).transpose(1, 2, 0) / 255.0
    plt.imshow(cat_mean_image)
    plt.title("Μέση εικόνα για την κατηγορία 'cat'")
    plt.axis('off')
    plt.savefig("mean_cat.png", bbox_inches='tight', pad_inches=0)
    plt.show()
    '''

main()