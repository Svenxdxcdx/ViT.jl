using VisionTransformer: image_to_input_loop, conv2d_sk_p0_loop,add_bias!
@testset "image_to_input_loop" begin
    img = ViTImage{Float32}(2,2,Float32.(1:12))
    A = image_to_input_loop(img)
    @test eltype(A) == Float32
    @test size(A) == (2,2,3,1)
    @test A[1,1,1,1] == 1
    @test A[1,1,2,1] == 2
    @test A[1,1,3,1] == 3
    @test A[1,2,1,1] == 7
    @test A[1,2,2,1] == 8
    @test A[1,2,3,1] == 9
    @test A[2,1,1,1] == 4
    @test A[2,1,2,1] == 5
    @test A[2,1,3,1] == 6
    @test A[2,2,1,1] == 10
    @test A[2,2,2,1] == 11
    @test A[2,2,3,1] == 12
end

@testset "conv2d_sk_p0_loop" begin
    base = reshape(Float32.(1:16), 4,4)

    @testset "one channel, one filter" begin
        inp  = reshape(base,4,4,1,1)
        w = reshape(Float32.(1:4),2,2,1,1)
        out = conv2d_sk_p0_loop(w,inp)

        @test size(out) == (2,2,1,1)
        @test eltype(out) == Float32
        @test out[1,1,1,1] == 44
        @test out[2,1,1,1] == 64
        @test out[1,2,1,1,] == 124
        @test out[2,2,1,1] == 144
    end

    @testset "three channels, two filters" begin
        inp = zeros(Float32,4,4,3,1)
        for c in 1:3
            inp[:,:,c,1] = c .* base
        end
        w = zeros(Float32,2,2,3,2)
        w[:,:,1,1] = reshape(Float32.(1:4),2,2)
        w[:,:,2,1] .= 1
        w[:,:,3,1] .= 2
        w[:,:,:,2] .= 1

        out = conv2d_sk_p0_loop(w,inp)
    
        @test size(out) == (2,2,2,1)
        #Filter1
        @test out[1,1,1,1] == 156
        @test out[2,1,1,1] == 240
        @test out[1,2,1,1] == 492
        @test out[2,2,1,1] == 576
        #Filter2
        @test out[1,1,2,1] == 84
        @test out[2,1,2,1] == 132
        @test out[1,2,2,1] == 276
        @test out[2,2,2,1] == 324
    end

    @testset "Float16 Weights" begin
        inp = reshape(base,4,4,1,1)
        w = reshape(Float16.(1:4),2,2,1,1)
        out = conv2d_sk_p0_loop(w,inp)
        @test eltype(out) == Float32
        @test out[1,1,1,1] == 44
    end

    @testset "input checks" begin
        w = ones(Float32,2,2,3,1)
        @test_throws DimensionMismatch conv2d_sk_p0_loop(w,ones(Float32,4,4,1,1))# channels differ
        @test_throws ArgumentError conv2d_sk_p0_loop(w,ones(Float32,4,4,3,2))# batch of 2
        @test_throws DimensionMismatch conv2d_sk_p0_loop(w,ones(Float32,5,5,3,1))# not divisible
    end

    @testset "add_bias!" begin
        @testset "correct inputs" begin
            inp = reshape(Float32.(1:8),2,2,2,1)
            b = zeros(Float32,1,1,2)
	        b[1,1,1] = 10
	        b[1,1,2] = 20
            add_bias!(inp,b)
            @test inp[1,1,1,1] == 11
            @test inp[2,1,1,1] == 12
            @test inp[1,2,1,1] == 13
            @test inp[2,2,1,1] == 14

            @test inp[1,1,2,1] == 25
            @test inp[2,1,2,1] == 26
            @test inp[1,2,2,1] == 27
            @test inp[2,2,2,1] == 28
        end

        @testset "invalid inputs" begin
            inp = reshape(Float32.(1:8),2,2,2,1)
            
            @test_throws DimensionMismatch add_bias!(inp,zeros(Float32,1,1,3))
            @test_throws DimensionMismatch add_bias!(inp,zeros(Float32,2,1,1))
        end
    end
end