# Clean Linux check of the submission: Python 3.12, gymnasium 1.2.2, pygame 2.6.1, box2d-py 2.3.5 built from source.
# Another folder inside submission/: --build-arg SUB=submission/candidate
#   docker build -f common/docker/Dockerfile --target out --output type=local,dest=results/linux .
FROM python:3.12-slim AS base
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends build-essential swig > /dev/null
WORKDIR /check
ARG SUB=submission/Group_winnersHaveMoreTokens
COPY student_files student_files
RUN pip install -q --root-user-action=ignore swig setuptools wheel && pip install -q --root-user-action=ignore -r student_files/environment.txt
COPY ${SUB}/Imitation_CNN/requirements.txt a.txt
COPY ${SUB}/PPO_Beta/requirements.txt b.txt
COPY ${SUB}/Imitation_CNN/requirements-train.txt c.txt
RUN pip install -q --root-user-action=ignore -r a.txt && pip install -q --root-user-action=ignore -r b.txt && mkdir /out

FROM base AS validate
ARG SUB=submission/Group_winnersHaveMoreTokens
COPY ${SUB} sub
RUN set -e; (python -V; uname -sr; pip freeze | grep -i -E "gymnasium|pygame|box2d|numpy|torch") | tee /out/versions.txt; \
    for a in Imitation_CNN PPO_Beta; do python student_files/validate.py sub/$a > /out/validate_$a.txt 2>&1 || (cat /out/validate_$a.txt; exit 1); cat /out/validate_$a.txt; done

FROM validate AS smoke
RUN set -e; pip install -q --root-user-action=ignore -r c.txt; \
    for a in Imitation_CNN PPO_Beta; do (cd sub/$a && python train.py --smoke $( [ $a = PPO_Beta ] && echo --num-envs 2 )) > /out/train_smoke_$a.txt 2>&1 || (tail -40 /out/train_smoke_$a.txt; exit 1); tail -3 /out/train_smoke_$a.txt; done

# only validate.py: --target out-validate
FROM scratch AS out-validate
COPY --from=validate /out /

FROM scratch AS out
COPY --from=smoke /out /
