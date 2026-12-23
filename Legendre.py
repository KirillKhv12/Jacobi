

import numpy as np
from scipy.optimize import curve_fit

epsilon = 1e-6

class EigenvalueCalculatorLinearAlgebra:
    def calculate_largest_eigenvalue(self,matrix,size):
        print("Calculating eigenvalues for size:",size)
        matrix = np.array(self.M,dtype=np.float32)
        matrix = np.dot(matrix.T,matrix)
        eigenvalues = np.linalg.eigvals(matrix)
        #result = max((eigenvalues*eigenvalues.conjugate()).real)
        #eigenvalues = np.sqrt(result).real
        #print("finished calculating eigenvalues")
        return max(eigenvalues,key = abs)


class EigenvalueCalculatorAscent:
    #not debugged
    def calculate_largest_eigenvalue(self,matrix,size):
        
        M = np.array(matrix,dtype=np.float32)

        for _ in range(1000):
            b_k = np.random.rand(self.size).astype(np.float32)
            b_k /= np.linalg.norm(b_k)

            rayleigh_quotient = np.dot(b_k.T, np.dot(matrix, b_k)) 

            if abs(np.dot(matrix, b_k) - rayleigh_quotient * b_k).max() < epsilon:
                break

class EigenvalueCalculatorPowerIteration:
    def calculate_largest_eigenvalue(self,matrix,size):
        #M = np.array(matrix,dtype=np.float32)
        b_k = np.random.rand(size).astype(np.float32)
        b_k /= max(b_k)

        for _ in range(1000):
            b_k1 = np.dot(matrix, b_k)
            b_k1/= max(b_k1,key=abs)
            if np.linalg.norm(b_k1 - b_k) < epsilon:
                break
            b_k = b_k1

        return np.linalg.norm(np.dot(matrix,b_k1)) / np.linalg.norm(b_k1)


class JacobiMatrix:
    M=[[0]]
    N=2
    size = 1
    
    def increase_size_even(self):
        M = self.M
        new_M = np.zeros((self.size+1, self.size+1), dtype=np.int8)
        for i in range(self.size):
            for j in range(self.size):
                new_M[i][j]=M[i][j]
        self.M=new_M
        self.size+=1
        self.N+=1

    def increase_size_odd(self):
        M = self.M
        for i in range(self.size-1):
            for j in range(self.size-1):
                M[i][j]=M[i+1][j+1]
        self.N+=1
 
    def populate_last_row_and_column(self):
        ub = 2*self.N-1
        r = self.size - 1
        num = self.N-(self.N%2)+1
        M = self.M
        if ub%4==1:
            for i in range(r):
                js=jacobi_symbol(num,ub)
                M[i][r]=js
                M[r][i]=js
                num+=2
        else:
            mult = (num+2)%4-2
            for i in range(r):
                js=jacobi_symbol(num,ub)
                M[i][r]=js
                M[r][i]=js*mult
                mult=-mult
                num+=2


    

    def next(self,eigenvalue_calculator=EigenvalueCalculatorPowerIteration()):
        if self.N%2==0:
            self.increase_size_even()
        else:
            self.increase_size_odd()
        self.populate_last_row_and_column()
        return eigenvalue_calculator.calculate_largest_eigenvalue(self.M,self.size)/np.sqrt(self.N)


def generate_odd_primes(n):
    """Generate all prime numbers up to n using the Sieve of Eratosthenes."""
    if n < 2:
        return []
    
    is_prime = [1] * (n + 1)
    is_prime[0] = is_prime[1] = 0
    
    for i in range(2, int(n**0.5) + 1):
        if is_prime[i]==1:
            for j in range(i*i, n + 1, i):
                if is_prime[j]==1:
                    is_prime[j] = i
    
    return ([num for num in range(3, n + 1) if is_prime[num]==1],is_prime)

def legendre_symbol(a, p):
    """Calculate the Legendre symbol (a/p) using Euler's criterion."""
    a = a % p
    result = pow(a, (p - 1) // 2, p)
    return -1 if result == p - 1 else result

def jacobi_symbol(m,n):
    """Calculate the Jacobi symbol (m/n)."""
    if n <= 0 or n % 2 == 0:
        raise ValueError("n must be a positive odd integer.")
    
    m = m % n
    result = 1
    
    while m != 0:
        while m % 2 == 0:
            m //= 2
            if n % 8 in [3, 5]:
                result = -result
        
        m, n = n, m  # Swap m and n
        
        if m % 4 == 3 and n % 4 == 3:
            result = -result
        
        m = m % n
    
    return result if n == 1 else 0

def main1():
    f = open("legendre_output.txt","w")
    N = 1000
    #primes,is_prime = generate_odd_primes(N)
    jacobi_matrix = JacobiMatrix()
    for i in range(N):
        f.write(f"{jacobi_matrix.next():.4f}\n")
        print(i)
    #print(f"Primes up to {N}: {primes}")
    #print(jacobi_matrix.M)
    f.close()

class logarithm1:
    @staticmethod
    def logarithm(x,a,b,d):
        return a*(np.log(x*b)**d)
    @staticmethod
    def get_bounds():   
        return ([0,0,0],[np.inf,np.inf,np.inf]) 
    @staticmethod
    def calc(x,params):
        return logarithm1.logarithm(x,params[0],params[1],params[2])    
    @staticmethod
    def toString():
        return "a*log(x*b)^d"
#initial_guess1 = (1.0,1.0,1.0)

class logarithm1_5:
    @staticmethod
    def logarithm(x,a,b):
        return a*np.sqrt(np.log(x*b))
    @staticmethod
    def get_bounds():   
        return ([0,0],[np.inf,np.inf]) 
    @staticmethod
    def calc(x,params):
        return logarithm1_5.logarithm(x,params[0],params[1])    
    @staticmethod
    def toString():
        return "a*log(x*b)^0.5"

class logarithm2:
    @staticmethod
    def logarithm(x,a,b,c,d,e):
        return a*np.log(np.log(x*b+c))**d+e
    @staticmethod  
    def get_bounds():
        return ([0,0.01,0,0,-np.inf],[np.inf,np.inf,np.inf,np.inf,np.inf])     
    @staticmethod
    def calc(x,params):
        return logarithm2.logarithm(x,params[0],params[1],params[2],params[3],params[4])
    @staticmethod
    def toString():
        return "a*log(log(x*b+c))^d+e"


class logarithm3:
    @staticmethod
    def logarithm(x,b,d,e):
        return (np.log(np.log(np.log(b*x)))**d)+e
    @staticmethod
    def get_bounds():
        return ([0.01,0,-np.inf],[np.inf,np.inf,np.inf]) 
    @staticmethod
    def calc(x,params):
        return logarithm3.logarithm(x,params[0],params[1],params[2])      
    @staticmethod
    def toString():
        return "log(log(log(b*x)))^d+e"

class logarithm_c:
    @staticmethod
    def logarithm(x,a):
        return a
    @staticmethod
    def get_bounds():
        return ([-np.inf,],[np.inf,])
    @staticmethod
    def calc(x,params):
        return logarithm_c.logarithm(x,params[0])
    @staticmethod
    def toString():
        return "constant a"

def main2(logarithm):
    f = open("legendre_output_normalized.txt","r")
    lines = f.readlines()
    f.close()
    l = len(lines)
    lines = lines[:10000]    
    y = np.zeros(len(lines))
    i=0
    for line in lines:
        y[i]=float(line.strip())**2
        i+=1
    x = np.arange(l-10000,l)
    popt, _ = curve_fit(logarithm.logarithm,x, y,bounds=logarithm.get_bounds(),maxfev=100000)
    sum = 0.0
    for i in range(10000):
        sum += (logarithm.calc(x[i],popt) - y[i])**2
    print("Fitting function:", logarithm.toString())
    print("Fitted parameters:", popt)
    print("Sum of squared differences:", sum)
    print("average squared difference:", sum/len(x))

# Example usage
if __name__ == "__main__":
    main2(logarithm3)