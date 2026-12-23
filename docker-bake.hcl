variable "REGISTRY" {
    default = "docker.io"
}

variable "REGISTRY_USER" {
    default = "ashleykza"
}

variable "APP" {
    default = "runpod-worker-real-esrgan"
}

variable "RELEASE" {
    default = "3.2.0"
}

variable "UV_VERSION" {
    default = "0.13.15"
}

variable "CUDA_VERSION" {
    default = "12.9.2"
}

target "default" {
    dockerfile = "Dockerfile"
    tags = ["${REGISTRY}/${REGISTRY_USER}/${APP}:${RELEASE}"]
    args = {
        RELEASE = "${RELEASE}"
        CUDA_VERSION = "${CUDA_VERSION}"
        UV_VERSION = "${UV_VERSION}"
    }
}
