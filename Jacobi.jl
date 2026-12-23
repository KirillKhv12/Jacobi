using LinearAlgebra
using Random
using Printf
using Base.Threads

#julia --threads 4 Jacobi.jl

const epsilon = 1e-6

struct EigenvalueCalculatorLinearAlgebra
end

function prep(matrix,size,N)
    m_b = similar(matrix, Int16);
    mul!(m_b, transpose(matrix), matrix)
    for i in 1:size
        m_b[i,i]+=N
    end
    return m_b
end

function calculate_largest_eigenvalue_GPU(matrix, b_k, size,N,l)
    mat = matrix
    #b_k = AMDGPU.rand(Float32, size)
    #b_k = ones(Float32, size)
    #b_k ./= maximum(abs,b_k)
    #b_k1 =zeros(Float32, size)
    m = 0.0
    #m_b = transpose(matrix)*matrix

    #println("matrix",m_b)

    #b_gpu = ROCArray(b_k)

    for i in 1:100000
        b_k1 = mat * b_k
        #println("b_k1: ", b_k1)
        m = maximum(abs,b_k1)
        #if m == 0.0
        #    break
        #end
        b_k1 ./= m
        if maximum(abs,b_k1 - b_k) < epsilon
            println("Converged in ", i, " iterations.")
            break
        end
        b_k = b_k1
    end

    #mat = matrix = nothing
    #m = norm(m_b * b_k) / norm(b_k) - N
    m-=N
    println("Estimated largest eigenvalue for size ", size, ": ", m)

    push!(l,(N,m,b_k))
    #@lock f begin
    #    println(f, @sprintf("%i    %.6f",N, sqrt(m/N)))
    #end
    
end

function calculate_largest_eigenvalue_LinearAlgebra(matrix, b_k,size,N)
    println("Calculating eigenvalues for size: ", size)
    #mat = matrix

    mat = similar(matrix, Int16);
    mul!(mat, transpose(matrix), matrix)
 

    #mat = transpose(mat) * mat
    #println(mat)
    eigenvalues = eigen(mat).values
    #println("Eigenvalues: ")
    #println(eigenvalues)
    max_eigenvalue = maximum(abs,eigenvalues)
    println("Max eigenvalue: ", max_eigenvalue)
    return b_k,max_eigenvalue
end

struct EigenvalueCalculatorPowerIteration
end

function calculate_largest_eigenvalue_PowerIteration(matrix, b_k, size,N)
    #b_k = rand(Float32, size)
    #b_k ./= maximum(abs,b_k)
    #b_k1 =zeros(Float32, size)
    m = 0.0
    #m_b = transpose(matrix)*matrix

    m_b = similar(matrix, Int16);
    mul!(m_b, transpose(matrix), matrix)
    

    #s_N = floor(sqrt(N))
    #caution: max_byte Int8 is 128^2 = 16384, so N has to be less than that
    for i in 1:size
        m_b[i,i]+=N
    end

    println("matrix",m_b)

    for i in 1:10000
        b_k1 = m_b * b_k
        #println("b_k1: ", b_k1)
        m = maximum(abs,b_k1)
        #if m == 0.0
        #    break
        #end
        b_k1 ./= m
        if maximum(abs,b_k1 - b_k) < epsilon
            println("Converged in ", i, " iterations.")
            break
        end
        b_k = b_k1
    end
    #for i in 1:size
    #    matrix[i,i]-=s_N
    #end
    m = norm(m_b * b_k) / norm(b_k) - N
    #m-=size
    println("Estimated largest eigenvalue for size ", size, ": ", m)
    
    return b_k,m
end

mutable struct JacobiMatrix
    M::Matrix{Int8}
    elements::Vector{Int}
    v::Vector{Float64}
    N::Int
    size::Int

    function JacobiMatrix(m,elements,N,v,size)
        new(m,elements,v,N,size)
    end
end

function increase_size(jm::JacobiMatrix)
    M = jm.M 
    new_M = zeros(Int8, jm.size + 1, jm.size + 1)
    for i in 1:jm.size
        for j in 1:jm.size
            new_M[i, j] = M[i, j]
        end
    end
    push!(jm.elements, 2*jm.N+1)
    push!(jm.v, jm.v[jm.size])
    jm.M = new_M
    jm.size += 1
end

function decrease_size(jm::JacobiMatrix)
    M = jm.M
    new_M = zeros(Int8, jm.size - 1, jm.size - 1)
    for i in 1:(jm.size - 1)
        for j in 1:(jm.size - 1)
            new_M[i, j] = M[i+1, j+1]
        end
    end
    popfirst!(jm.elements)
    popfirst!(jm.v)
    jm.M = new_M
    jm.size -= 1
end

function shift(jm::JacobiMatrix)
    M = jm.M
    for i in 1:(jm.size - 1)
        for j in 1:(jm.size - 1)
            M[i, j] = M[i + 1, j + 1]
        end
    end
    elememts = jm.elements
    v = jm.v
    for i in 1:(jm.size - 1)
        v[i] = v[i + 1]
        elememts[i] = elememts[i + 1]
    end
    elememts[jm.size] = 2*jm.N+1
end

function jacobi_symbol(m, n)
    if n <= 0 || n % 2 == 0
        throw(ArgumentError("n must be a positive odd integer."))
    end

    m = mod(m, n)
    result = 1

    while m != 0
        while m % 2 == 0
            m ÷= 2
            if n % 8 == 3 || n % 8 == 5
                result = -result
            end
        end

        m, n = n, m

        if m % 4 == 3 && n % 4 == 3
            result = -result
        end

        m = mod(m, n)
    end

    return n == 1 ? result : 0
end

function populate_last_row_and_column(jm::JacobiMatrix)
    ub = 2 * jm.N + 1
    r = jm.size
    #num = jm.N - (jm.N % 2) + 1
    M = jm.M
    i = 1
    if isodd(jm.N)
        for element in jm.elements
            js = jacobi_symbol(element, ub)
            M[i, r] = js
            M[r, i] = js * (-(element % 4) + 2)
            i += 1
        end
    else
        for element in jm.elements
            js = jacobi_symbol(element,ub)
            M[i, r] = js
            M[r, i] = js
            i += 1
        end
    end
end

function isSquareFree(ps,n)
    for p in ps
        if p>n
            return true
        end
        if n % p ==0
            return false
        end
    end
end


function next(jm::JacobiMatrix, ps,l,t)
    should_drop_first = (jm.N+1 == jm.elements[1])

    if isSquareFree(ps,2*jm.N+1)
        if should_drop_first
            shift(jm)
        else
            increase_size(jm)
        end
        populate_last_row_and_column(jm)
    elseif should_drop_first
        decrease_size(jm)
    else
        jm.N += 1
        return
    end
    
    #println("Current size: ", jm.size)
    #println("Current N: ", jm.N+1)
    #println("Current Matrix: ")
    #for i in 1:jm.size
    #    println(jm.M[i,:])
    #end
    #println("Current Vector", jm.v)

    new_m = prep(jm.M,jm.size,jm.N)
    #wait(t)
    size = jm.size
    N = jm.N
    v = copy(jm.v)
    push!(t,@spawn calculate_largest_eigenvalue_GPU(new_m,v, size,N,l))
    jm.N += 1
    #return sqrt(eigenvalue/(jm.N-1))
end


function generate_odd_prime_squares(n)
    if n < 3
        return Int[]
    end

    is_prime = ones(Int, n + 1)
    is_prime[1] = 0
    is_prime[2] = 1

    for i in 2:floor(Int, sqrt(n))
        if is_prime[i] == 1
            for j in i*i:i:n
                if is_prime[j] == 1
                    is_prime[j] = i
                end
            end
        end
    end

    primes = [num^2 for num in 3:n if is_prime[num] == 1]
    return primes
end

function legendre_symbol(a, p)
    a = mod(a, p)
    result = powermod(a, (p - 1) ÷ 2, p)
    return result == p - 1 ? -1 : result
end

# Example usage
function main(max_N)
    ps = generate_odd_prime_squares(max_N)
    t = Task[]
    l = Vector{Tuple{Int,Float64,Vector{Float64}}}()
    l_eig = 0.0
    l_v = Vector{Float64}([1.0])
    n_N = 2
    open("legendre_output_normalized_parallel.txt", "w") do f
        
        jacobi_matrix = JacobiMatrix(zeros(1,1),Vector{Int}([3]),n_N,l_v,1)
    
        for i in n_N:max_N
            next(jacobi_matrix,ps,l,t)
            
            #println("step", i, "done")
            if (i % 10 == 1) || (i == max_N)
                wait.(t)
                empty!(t)
                sort!(l, by=x->x[1])

                for j in n_N:(n_N+9)
                    if (length(l)>0) && (l[1][1]==j) 
                        l_eig = l[1][2]
                        l_v = l[1][3]
                        println(f, @sprintf("%.6f",sqrt(l_eig/j)))
                        println("Eigenvalue found for N=", j, "  ",sqrt(l_eig/j))
                        popfirst!(l)
                    else
                        if j<= max_N
                            println("No eigenvalue found for N=", j, "  ",sqrt(l_eig/j))
                            println(f, @sprintf("%.6f",sqrt(l_eig/j)))
                        end 
                    end
                end
                jacobi_matrix.v = l_v
                n_N+=10
            end  
        end
    end   
end

#println(generate_odd_prime_squares(100))

#main(3262)

#main(6)

main(30)
