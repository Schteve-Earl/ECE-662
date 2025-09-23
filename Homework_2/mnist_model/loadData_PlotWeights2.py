import pickle
import matplotlib
matplotlib.use("TkAgg") 
from Run_Michael_Nielsen_MNIST_program_Network1 import MyClass
 
#class MyClass():
#    def __init__(self, param):
#        self.param = param
 
def load_object(filename):
    try:
        with open(filename, "rb") as f:
            return pickle.load(f)
    except Exception as ex:
        print("Error during unpickling object (Possibly unsupported):", ex)
 
data = load_object("Net.pickle")
dict_data = data.param
print('type(data) =', type(data))
print('type(data_dict =',type(dict_data)) 
print('list(dict_data) =',list(dict_data))

w_2 = dict_data['w2']
b_2 = dict_data['b2']
w_3 = dict_data['w3']
b_3 = dict_data['b3']

w2 = data.weights[0]
w3 = data.weights[1]
b2 = data.biases[0]
b3 = data.biases[1]

import matplotlib.pyplot as plt
print()
print("Plot the W2 weights")
print
for j in range(30):
    h1_image = w2[j].reshape(28,28)
    print()
    print("The weights into h{0} have image ".format(j))
    plt.imshow(h1_image,cmap='BuPu', origin='upper')
    plt.colorbar()

    plt.show()
    print()
print()
print("Plot the W3 weights.")
print()
for j in range(10):
    print("The weights into output {0} are".format(j))
    plt.plot(w3[j],'o')
    plt.show()
    print()