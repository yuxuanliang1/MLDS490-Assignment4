job "a4-ga-official-gpu-1211" {
  datacenters = ["dc1"]
  type = "batch"

  constraint {
    attribute = "${node.unique.name}"
    value     = "mlds-deepdish5"
  }

  group "part1" {
    restart {
      attempts = 0
    }
    reschedule {
      attempts  = 0
      unlimited = false
    }

    task "pipeline" {
      driver = "docker"
      user   = var.uid_gid

      config {
        image   = "debian:trixie-slim"
        runtime = "nvidia"
        command = "/bin/bash"
        args    = ["${var.project}/cluster/run.sh", var.project, var.data, var.output, var.device, var.stage]
        volumes = ["${var.project}:${var.project}:ro", "${var.data}:${var.data}:ro", "${var.output}:${var.output}", "/opt/tljh/user:/opt/tljh/user:ro"]
      }

      resources {
        cpu    = 3500
        memory = 4096
        device "nvidia/gpu" { count = 1 }
      }
    }
  }
}

variable "project" { type = string }
variable "data" { type = string }
variable "output" { type = string }
variable "uid_gid" { type = string }
variable "device" { type = string }
variable "stage" { type = string }
