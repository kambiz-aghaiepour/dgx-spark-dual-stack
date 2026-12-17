#!/bin/bash
# TensorFold profile: glm53-1104, the only profile on this TP3 branch. The recipe is the pinned
# GLM-5.3-Flash-DGX-Sparks-1104 fork (kambiz-aghaiepour, branch tp3-support — TP=3 on a switch via
# scripts/tp3.sh + start-tp3.sh/stop-tp3.sh), checkout ~/glm1104, serving GLM-5.3-Flash-EXL3 (Ablit)
# on port 8000, TP=3 over the switch. Everything else (mia-dsv41, glm53, the vLLM stack) was a
# 2-node setup and is not part of this branch.
#
# One systemd unit (spark-tensorfold.service) runs the profile, and spark-stack-switch keeps that
# unit's boot enablement in step with stack.conf.
#
# Sourced by spark-stack-switch, spark-tensorfold-start|stop, spark-tensorfold-watchdog and
# spark-model-select (tf_profile_tp feeds the TP column and the archive node fan-out).
# Overridable for tests: SPARK_GLM1104_DIR, SPARK_GLM1104_MODEL, SPARK_GLM1104_CONTAINER,
# SPARK_GLM1104_ENV, SPARK_STACK_CONF.

TF_PROFILES="${TF_PROFILES:-glm53-1104}"
TF_DEFAULT_PROFILE="${TF_DEFAULT_PROFILE:-glm53-1104}"

tf_stack_conf() { echo "${SPARK_STACK_CONF:-$HOME/.config/spark-vllm/stack.conf}"; }

tf_default_profile() { echo "$TF_DEFAULT_PROFILE"; }

tf_known_profile() {  # $1 profile
  case " $TF_PROFILES " in *" ${1:-} "*) return 0 ;; *) return 1 ;; esac
}

tf_profile() {  # the profile stack.conf names, validated; the default when it names nothing known
  local p=""
  [ -f "$(tf_stack_conf)" ] && p=$(sed -n 's/^TF_PROFILE=//p' "$(tf_stack_conf)" 2>/dev/null | head -1)
  if tf_known_profile "$p"; then echo "$p"; else echo "$TF_DEFAULT_PROFILE"; fi
}

tf_profile_dir() {  # $1 profile -> the recipe checkout that serves it
  echo "${SPARK_GLM1104_DIR:-$HOME/glm1104}"
}

tf_profile_model() {  # $1 profile -> the model id its API serves (probes, verify)
  echo "${SPARK_GLM1104_MODEL:-GLM-5.3-Flash-EXL3}"
}

tf_profile_container() {  # $1 profile -> its container name on every Spark
  echo "${SPARK_GLM1104_CONTAINER:-glm53-spark}"
}

tf_profile_image() {  # $1 profile -> the image repository its recipe expects
  echo "tensorfold-glm53-spark"
}

tf_profile_env_file() {  # $1 profile -> a KEY=VALUE file start.sh needs, kept out of the checkout and the unit
  echo "${SPARK_GLM1104_ENV:-$HOME/.config/spark/glm53-1104.env}"
}

tf_profile_setup() {  # $1 profile -> the installer in this repo
  echo "setup-glm1104-recipe.sh"
}

tf_profile_start_script() {  # $1 profile -> the recipe's start (TP=3 on a switch)
  echo "start-tp3.sh"
}

tf_profile_stop_script() {  # $1 profile -> the recipe's stop
  echo "stop-tp3.sh"
}

tf_profile_tp() {  # $1 profile -> tensor-parallel degree (selector TP column, node fan-out)
  echo 3
}

tf_profile_note() {  # $1 profile -> one line for logs
  echo "GLM-5.3-Flash-EXL3 (TensorFold 1.3.0 native, Ablit weights, TP=3 on a switch, rootful podman)"
}
