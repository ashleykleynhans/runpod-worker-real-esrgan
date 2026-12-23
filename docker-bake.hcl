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
    default = "3.2.2"
}

variable "UV_VERSION" {
    default = "0.14.0"
}

variable "CUDA_VERSION" {
    default = "13.0.3"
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
