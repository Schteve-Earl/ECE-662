import MNIST_Loader
import matplotlib
matplotlib.use("TkAgg") 
import matplotlib.pyplot as plt
import network
import equinox_network
net = network.Network([784, 30, 10])
e_net = equinox_network.MNISTClassifier([784, 30, 10])

# Load data from MNIST_loader
training_data, validation_data, test_data = MNIST_Loader.load_data_wrapper()

# Train the networks
print("Training original network")
net.SGD(training_data, epochs=7, mini_batch_size=10, eta=3.0, test_data=test_data)

print("Training equinox network")
e_net.train(training_data, epochs=7, mini_batch_size=10, eta=3.0, test_data=test_data)

# Get all the weights and biases
w2_net = net.weights[0]
b2_net = net.biases[0]
w3_net = net.weights[1]
b3_net = net.biases[1]

e_params = e_net.extract_params()
w2_e_net = e_params["weights"][0]
b2_e_net = e_params["biases"][0]
w3_e_net = e_params["weights"][1]
b3_e_net = e_params["biases"][1]


print("\nCompare W2 weights\n")
for j in range(30):
    h1_image_net = w2_net[j].reshape(28, 28)
    h1_image_e_net = w2_e_net[j].reshape(28, 28)

    plt.figure(figsize=(6, 3))

    # Left: original Nielsen network
    plt.subplot(1, 2, 1)
    plt.title(f"Original h{j}")
    plt.imshow(h1_image_net, cmap="BuPu", origin="upper")
    plt.colorbar()

    # Right: Equinox network
    plt.subplot(1, 2, 2)
    plt.title(f"Equinox h{j}")
    plt.imshow(h1_image_e_net, cmap="BuPu", origin="upper")
    plt.colorbar()

    plt.tight_layout()
    plt.show()

print("\nCompare W3 weights\n")
for j in range(10):
    plt.figure(figsize=(6, 3))

    # Left: original Nielsen network
    plt.subplot(1, 2, 1)
    plt.title(f"Original output {j}")
    plt.plot(w3_net[j], "o")

    # Right: Equinox network
    plt.subplot(1, 2, 2)
    plt.title(f"Equinox output {j}")
    plt.plot(w3_e_net[j], "o")

    plt.tight_layout()
    plt.show()