using VisionTransformer: image_to_input_loop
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